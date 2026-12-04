# Rebuild Pressure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task
> by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `src/fluidity/pressure/`: where the liquid is (`ComputeDistanceToSurface`, `FindLiquidSurface`), the
boundary between two liquids that do not mix, air pockets, the open sea, the cell equations over face pieces, the solve
with its ladder, the pieces viscosity's joint solve and gas reuse, the one stop rule, blocking materials and sealed gas
inside the solve (A18), and the same solve batch by batch (A15), on the CPU and (compiled, not run) on the GPU.

**Architecture:** Namespace `fluidity::pressure`. Each operation has one public header, a private `_cpu.cc` and, on the
GPU, a `_gpu.cu` declared in a private `_gpu.h`; both halves call a shared `<operation>_steps.h` and the shared helpers
of design 3. Inputs of later modules (solids' coverage, pushes and material faces; gas arrays and sealed blobs;
materials' stiffness; the step's arrays) are built by hand in the tests, each null and set.

**Tech Stack:** `AGENTS.md` "Language" (host C++23, device C++20 subset); Typst, CeTZ; Lean 4; Python standard library.

**Spec:** `docs/superpowers/specs/modules/05-pressure-design.md` ("the design": section 3 the contract, its shared
helpers included; section 7 the tests; "Ruling N" is its decision 30, 31 or 32) and
`docs/superpowers/specs/2026-11-13-production-rebuild-design.md`. Revisions are listed in
`2026-11-14-rebuild-05-pressure-revisions.md` beside this file, never in it.

## Global Constraints

- **Authority.** `AGENTS.md` and `docs/glossary.md` on `rebuild` govern names, comments, structure, tests, the gate and
  commits (never the planning checkout's `AGENTS.md`); the dispatch template carries the git rules and kept-out words.
  Design section 3 is the contract: a task implements what it names exactly; anything else it decides is a "Plan
  decision", listed at hand-over. If the design is wrong: stop BLOCKED with a counterexample (grid, place, expected,
  actual); no corrected rule is built before its defining test.
- **Every task** is one checkbox: failing tests first, see them fail, implement, see them pass, the gate, one commit
  whose subject is the task's heading after `Task N:`; new public names in the message; glossary rows and paper text in
  the commit of the code that needs them. `Needs:` lists task numbers. A "row" is a design section 7 test row, with its
  setup, expected value and tolerance.
- **Briefs and reviews.** At dispatch the coordinator copies each design section a brief names into the brief file and
  adds "Consumes, checked": each consumed name with the header declaring it on the branch (a header in the `Touches` of
  a task in `Needs`, or of another module), checked against the code. An Opus review answers, with a traced example
  each, the task's numbered questions and two more: "which plausible wrong implementation do the tests accept?" and "is
  every number a new comment states (bytes, counts, bits, launches) true?". `Rejects:` names one the tests must reject.
  A Sonnet review keeps to its scope and checks the same comment numbers.
- **Paths.** A `Touches` path is under `src/fluidity/pressure/` unless it starts with `tests/`, `reference/`, `docs/`,
  `proofs/`, `base/` (`src/fluidity/base/`) or names a root file; a `main:` path without a folder is under
  `native/src/`. A new file goes in its folder's `CMakeLists.txt`; a new shared header gets its
  `.shared.gpu_compile.test.cu` (neither repeated). Shared test code is in `testing/`, library
  `fluidity_pressure_test_support` (Ruling 4) linking `fluidity_particles_test_support fluidity_grid_testing
  fluidity_base_testing`, never transfer's.
- **Tests.** Unit: one call or a short hand list, beside its header (`<header>[.<topic>][.no_gpu].test.cc`, the stem a
  header of the folder), at most 50 ms in debug. Functional: every loop over generated or random input, every-thread
  replay, scene, run of 100 steps or more and batched comparison, in `tests/pressure/<what it exercises>.test.cc`, `TIER
  functional`, at the sizes given (at most 60 s in release, inside the 1,800 s debug timeout; nobody cuts a size).
  "Identical" is every field by `ToFieldWords` (padding left out) and every double to the bit; a design row `...Bytes`
  is written `..._SameFields`. Known-open (Ruling 5): the test is `DISABLED_`; a second entry `add_test(NAME
  <Suite>.<Name> COMMAND <program> --gtest_filter=<Suite>.DISABLED_<Name> --gtest_also_run_disabled_tests)` has
  `WILL_FAIL TRUE`, labels `cpu;pressure;functional;known_open`, and a line in `docs/known-open-physics.md`.
- **Gate.** Stage, `uv run python tools/check_commit.py`, commit: `--speed quick` while working (exit 3, never the
  gate), `commit` before each commit, `full` before a push; nine steps (format, rules, message, cpu debug, cpu release,
  tidy, paper, proof, cuda; proof only beside the Lean project, `FluidiTy-rebuild` or `FluidiTy-proof`, so
  `FluidiTy-fix` uses `--only`; cuda in the colima container). Never `git stash`; no background process.
- **Git.** Local on `rebuild`; one push at the module end after a `full` gate (Task 83); CI read once per push; no pull
  request; `main` and other remote branches untouched. A fix is a new commit before the push, never a rebase. No
  trailer, tool or model name in a message; each commit gets its session note (`tools/add_session_note.py`), not pushed.
  Device code: last line `GPU: compiled, not run`. `main` is Y-up, read with `git show main:<path>`, never built or
  checked out; rotate with rows `{1,0,0},{0,0,-1},{0,1,0}`.
- **Implementer warnings.** (1) No local reuses a namespace constant's, member's or outer local's name (MSVC C4456 to
  C4459). (2) No `std::vector` range `insert`, `assign` or range constructor (C4530): `resize` and a loop. (3) Never
  `memcmp` a padded struct: field words. (4) No paper source line starts with `=`, `-`, `+` or `N.`. (5) No exceptions
  (only the CLI parser adapter has them); never `std::expected::value()`. (6) No name with refuse, band, tank, tile,
  slab, rows, family, margin, nudge, sample, gap, kernel, qualify, validate, provider, defect, or a `View` suffix.
- **Errors.** `PressureError` has 19 values, ending `kInternalFault`, `kOutOfMemory`; every failure of particles, grid,
  base and transfer is mapped in `failure_mapping.h` only. A state no input produces is `kInternalFault` in every build,
  listed under `Fails:`, reached by a test through a private form; never `kBadInput`, never an `assert` alone.
  `kOutOfMemory` also from a GPU half that cannot allocate its failure record (Ruling 12). The failure reported has the
  smallest key: a `kPass<Items>` of the `_steps.h` per item kind (from 1 in the CPU half's order, below 255, never a
  design step label; design 3), then the item (cell, corner or face place, then detail); no two items share a key.
- **Validity marks (Rulings 2, 13, 18, 20).** `GeometrySnapshot` and `SolvedArrays` carry `step_try`: 0 before a write,
  the try on success. An input marked not valid (`step_try` or build number 0) or written by an older call is
  `kWrongStageOrder`, equations and ladder included; `kWrongGridVersion` only for another grid version or block count.
- **Order of sums (design 5 step 20).** A grid-wide total: one partial per cell block (places ascending), then
  `math::TreeSum` in block order (`block_sums.h`, Task 13, with the buffers' `sum_buffers`). A per-group total (blob,
  sealed gas blob, free solid, air pocket): per block its members ascending, then `TreeSum` over its block partials
  ascending. A per-cell sum: one thread, own term then members ascending. No floating-point atomics.
- **Constants:** `kMinLiquidShare = 0.05`; gradient floor `1e-8`; 18 curvature points; cap `+2` widths;
  `max_volume_error_rate = 2e-5` 1/s; `jump_error_fraction = 1e-3`; `max_iterations = 256`; progress read every 8;
  Jacobi `2/3`; direct solve at 32 coarse cells; `heat_ratio = 1.4`; atmosphere 101325 Pa; `min_radius_in_cells = 2`; 64
  bisections (volume correction, wave number).
- **Tolerances** (design 6): CPU against GPU, discrete values equal; geometry and equations `1e-12 scale + 1e-300`;
  velocity after a solve `2 max_volume_error_rate w + 1e-9 max|u|`; pressure that times `face_density pressure_distance
  / dt`. Batched against one piece: discrete equal, the build `_SameFields`, solves within those bounds; two cuts, a
  repeat: `_SameFields`.
- **GPU.** `AGENTS.md` "Structure". GPU code reads a snapshot through `GeometrySnapshotOnProcessor`, never a grid value
  type. A failing item offers `ToPressureFailureKey(pass, place, detail, details_per_place)` (Task 15: `(pass << 56) |
  item`, 56-bit item, else `kInternalFault`) by `atomicMin` to the call's `PressureStatusRecord`; a second launch lets
  the minimum's item write the `PressureFailure`. A device task for operation `<op>`, public header `<header>` (the same
  stem unless named), creates its "device files": `<op>_gpu.h`, `<op>_gpu.cu`, `<header>.no_gpu.test.cc`
  (`GpuWithoutAGpu_IsRunOnCallFailed`), `tests/pressure/<op>_steps_in_every_thread_order.test.cc` (`cpu`:
  `grid/testing/thread_replay.h`, launch order and reverse, against the CPU) and `tests/pressure/<op>_on_gpu.test.cc`
  (`gpu`, results to `WriteResultDigest`, `OnGpu_MatchesCpu`, `OnGpuTwice_SameFields`); it measures its frames
  (`-Xptxas=-v`) into `k<Op>StackBytes` and `Read<Op>StackOnGpu` in `<op>_gpu.h`.
- **Shared headers read on the device** (transfer Ruling 17): no `std::array`, no `<expected>`, no grid value type, no
  namespace-scope array indexed at run time (a `FLUIDITY_CPU_AND_GPU` function instead); a fixed-size member is a C
  array marked `NOLINTNEXTLINE(modernize-avoid-c-arrays)`. Bodies number steps `// Step N:` as design 5.

## Before you start

On `rebuild`: Foundation, contact, grid, particles and transfer are built (`617d8bb1` holds Ruling 8's comment). Prove
it in a worktree with the Lean project, expecting exit 0:
`cd /Users/tychota/Documents/Code/openSource/FluidiTy-rebuild && uv run python tools/check_commit.py --speed full`.
Consumed names are in `src/fluidity/{base,grid,particles,transfer,contact}/*.h`, `base/testing/base_support.h`,
`grid/testing/{grid_support,thread_replay}.h`, `particles/testing/particles_support.h`. The gate runs every
`reference/**/*_test.py`.

## Review Focus

1. **A sealed blob with a large carried pressure** (1e5 Pa), compatible only to rounding: no drift along its constant;
   the offset restores the mean. Pinned: Task 44 `SolvePressure, SealedCubeWithLargeCarriedPressure_KeepsMean`.
2. **Negative cell coordinates in the ladder merge** (`grid::ComputeBigCell` halves with a floor). Pinned: Task 41
   `BuildPressureLadder, NegativeCoordinates_MergeWithFloor`.
3. **The surface a hair above a cell centre:** `liquid_share` raised to 0.05 and counted. Pinned: Task 24
   `FindLiquidSurface, SurfaceJustAboveCentre_ShareRaisedAndCounted`.
4. **Which pressure an air end sees** (sealed gas blob, tracked gas one step late, enclosed resolved pocket, atmosphere;
   a grid edge is atmosphere). Pinned: Task 32 `BuildPressureEquations, AirEndPrecedence_GasThenPocketThenAtmosphere`;
   Task 55 `AirEndPrecedence_SealedBlobFirst`.
5. **A sealed blob cut by a batch boundary:** totals, mean and rank-one sums from block partials over every batch.
   Pinned: Task 81 `SolvePressureInBatches, SealedCubeCutIntoThree_WithinToleranceAndSameFieldsForEveryCut`; per range:
   Task 24 `FindLiquidSurface, TwoRangesEqualOneRange_SameFields`.

### Task 0: Add the hyperbolic functions to the shared math
- [ ] **Kind:** definition. **Review:** Opus: (1) are the three in the may-differ group, with both library paths?
  **Needs:** none. **Touches:** `base/scalar_math.h`, `base/scalar_math.test.cc`,
  `base/testing/shared_math_runner_gpu.{h,cu}`. **Brief:** Ruling 14: `math::Tanh`, `Sinh`, `Cosh` beside `Exp`;
  `::tanh` under `__CUDACC__`, else `std::tanh`; `Owns:` and the group say "may differ in the last bits"; the GPU runner
  adds them to `last_bits`. Unit: `Tanh, Half_IsClosedForm` (`(e - 1) / (e + 1)`), `Tanh, EightHundred_IsOne` (exact),
  `Sinh, One_IsHalfOfEMinusInverse`, `Cosh, One_IsHalfOfEPlusInverse` (`kLastBitsTolerance`), `Cosh,
  SquareMinusSinhSquare_IsOne` (0.3, 1, 3; 1e-12). Rejects: `Tanh` as `Sinh / Cosh` (NaN at 800).
### Task 1: Describe where the liquid is and the pressure equation of one cell
- [ ] **Kind:** numerics. **Review:** Opus: (1) does `<proc-find-liquid-surface>` match design 5 A step by step? (2) are
  the signs of `flow_imbalance` and the correction the design's? **Needs:** none. **Touches:**
  `docs/method-paper/fluidity-method.typ`, `docs/glossary.md`. **Brief:** Design 1, 5 A to C, 8 items (1) to (6), 9, 11
  decision 1. `<sec-liquid-surface>` (after transfer's), `<sec-pressure>` (`<eq:pressure>`, step 15 with its term order;
  `<eq:correct>`, step 21), `<sec-tension>`, `<sec-pressure-law>`, `<sec-air-pockets>`; `<proc-find-liquid-surface>`
  numbered 1, 1b, 2, 3, 3b, 4 to 8 with "fails when"; the six tetrahedra on the 0-7 diagonal, their face split, the 18
  curvature points. Cite [21] to [24], [26]; notation `p`, `V`, `A`, `rho_f`, `d`, `dt`, `sigma`, `kappa`, `theta`, `K`,
  `J`. Glossary: design 9's "never say"; the others with their code (Tasks 6 to 12, 30, 39).
### Task 2: Describe the pressure solve, its check and the open sea
- [ ] **Kind:** numerics. **Review:** Opus: (1) does `<proc-solve-pressure>` match steps 13 to 21, one stop rule for
  every solve? **Needs:** 1. **Touches:** `docs/method-paper/fluidity-method.typ`, `docs/glossary.md`. **Brief:** Design
  5 C to E, step 1b, 8 items (7) to (11). `<sec-pressure-solve>`: conjugate gradient with one ladder pass (cite [25],
  [6]), merge by size level then `cell_coord / 2` with a floor, never across a blob, plain sums, Jacobi 2/3, direct
  solve at 32 cells (a sealed blob grounded at one cell), fixed-order sums; the check from the corrected velocity only,
  shared with the joint solve (cite [9]) and gas; the volume budget. `<sec-open-sea>`: ramp `x^2 (3 - 2x)`, weight `1 -
  exp(-ramp rate dt)`, second-order wave with return current, `omega^2 = g k tanh(k depth)` (cite [20]). Gas reuse; gas
  one step late at air ends. Two liquids: a distance per material, `(d_a - d_b) / 2`, a sharp boundary.
  `<proc-solve-pressure>` numbered 13 to 21. Glossary: ladder, rung, `connection_scale`, `own_weight`, push,
  `MaterialBoundary`, `low_share`.
### Task 3: Describe the coupled and the batched pressure solves
- [ ] **Kind:** numerics. **Review:** Opus: (1) do the three coupling equations match C2 (a), (b)? (2) 3 sweeps per
  iteration, 4 with a sealed blob? **Needs:** 2. **Touches:** `docs/method-paper/fluidity-method.typ`, `references.typ`
  (only absent entries), `docs/glossary.md`. **Brief:** Design 5 C2, F, 8 items (12), (13). `<sec-coupled-solve>`: why a
  lagged push is unstable when the added mass exceeds the body's (Banks, Henshaw and Schwendeman 2014; Robinson-Mosher
  et al. 2011), `<eq:material-face>` (`dt A^2 / m`, Fang et al. 2020's split), `<eq:sealed-gas-row>` (`V / (heat_ratio
  p0 dt)`; Aanjaneya 2013, Patkar et al. 2013), `<eq:sealed-gas-elimination>`, what stays one step late, the joint
  solve's unknowns (A24, A26, A27), the material's own stiffness left out. `<sec-solve-in-batches>`: what stays on the
  processor, one arithmetic, the two sum rules, labels joined, rung 1 by block, the sweeps, option (ii) rejected (Smith,
  Bjorstad and Gropp 1996); the six steps of `<proc-solve-pressure-in-batches>`. Glossary: blocking-material face,
  sealed gas blob, face mass, solve batch, sweep, batched layout, per-group total.
### Task 4: Draw the pressure figures
- [ ] **Kind:** mechanical. **Review:** Sonnet, scoped to: each figure shows what design 8 lists; labels resolve; no
  overlap. **Needs:** 3. **Touches:**
  `docs/method-paper/figures/pressure_{partly_filled_cell,face_piece_flow,air_pockets,
  ladder,coupled_faces,solve_batches}.typ`, `docs/method-paper/fluidity-method.typ`. **Brief:** Design 8; load
  `drawing-with-cetz`, use `figure_style.typ`; each caption says the one thing to see: `<fig-partly-filled-cell>` (a
  slanted solid, the liquid plane, the six tetrahedra, one clipped piece and its diagonal), `<fig-face-piece-flow>` (a
  big cell beside four small ones, flow and `pressure_distance` per piece, an air end with `liquid_share`),
  `<fig-air-pockets>` (enclosed, vented, unknown frontier, a missing block touching a solid), `<fig-pressure-ladder>`
  (rungs 0 to 2, siblings first, the gather), `<fig-coupled-faces>` (a column under a snow layer beside a sealed gas
  node), `<fig-solve-batches>` (sweeps A to D over three batches, rungs between B and C, copies).
### Task 5: Add the errors of the pressure module
- [ ] **Kind:** mechanical. **Review:** Sonnet, scoped to: 19 values in order, names, the asserted layout, the mapping
  against the test's table. **Needs:** 1. **Touches:** `pressure_error.h`, `pressure_error_message.{h,cc}`,
  `failure_mapping.h`, `pressure_error_message.test.cc`, `failure_mapping.test.cc`, `CMakeLists.txt` (new), root
  `CMakeLists.txt`, `tests/CMakeLists.txt`, `tests/pressure/CMakeLists.txt` (new). **Brief:** Design 3
  `pressure_error.h`, `failure_mapping.h`; Rulings 1, 11, 12. Plan decision: `PressureFailure` `static_assert` size 32,
  offsets 0, 4, 8, 16, 24 (else stop BLOCKED). `ToPressureFailure` of `ParticlesFailure`, `GridFailure`, `(BufferError,
  std::uint64_t bytes_asked)`, `RunOnError` (`grid::CheckGridVersion` maps as a `GridFailure`); `kNone` asserts; a value
  no enumerator names is `kInternalFault`. Unit: rows `ToName, EveryError`, `ToPressureFailure, EveryMappedValue` (a
  hand table of every enumerator but `kNone`); `ToMessage, EveryError_IsDistinctAndNotEmpty`; `PressureFailure,
  Default_HasNoIndexes`. Rejects: `kSizeMismatch` to `kBadInput`; `kGroupingStale` to `kWrongStageOrder`.
### Task 6: Add the liquid geometry types and face clipping
- [ ] **Kind:** numerics. **Review:** Opus: (1) is a corner area the integral of its barycentric weight over the blocked
  part? (2) does a shared header name a grid value type? **Needs:** 5. **Touches:** `geometry_types.{h,test.cc}`,
  `geometry_snapshot.h`, `viscosity_geometry.{h,test.cc}`, `geometry_clip_math.{h,test.cc}`,
  `tests/pressure/blocked_corner_areas_on_random_corners.test.cc`, `docs/glossary.md`. **Brief:** Design 3
  `geometry_types.h`, `geometry_snapshot.h` (Task 24 adds the conversion), `viscosity_geometry.h`,
  `ComputeBlockedCornerAreas`, the helpers through `ComputeLiquidShare`; 5 steps 4, 5; port the idea of
  `main:native/include/fluidity/base/liquid_boundary_geometry_math_3d.h:767-847` (face mode) without 64-epsilon checks.
  Unit, piece 0.1 m: `ComputeFaceAreas, NoSolidLiquidPlaneAcross_SplitsAreaExactly` (vertical, `z - 0.037`: air open
  `0.1 * 0.063`, open 0.01, 1e-12), `AllSolidDistancesZero_IsClosed`, `SlantedSolid_MatchesPolygonClip` (`x + y - 0.13`
  normalised, Sutherland-Hodgman in the test); `ComputeLiquidShare, NearZero_IsRaisedAndFlagged` (`(-1e-9, 0.1)`: 0.05),
  `OtherSideAlsoNegative_IsCappedAtOne`; `ComputeOpenFraction, HalfOpen_IsHalf`; `CellEighthGeometry, Size_Is96Bytes`
  (and 24). Functional: row `SumsToBlockedArea` (1,000 sets in `[-1, 1]`, `SplitMix64{kTestSeed}`, 1e-14 area).
  Glossary: the `CellGeometry` and `FacePieceGeometry` words. Rejects: an area from the share of open corners.
### Task 7: Add cell clipping into liquid, air and solid
- [ ] **Kind:** numerics. **Review:** Opus: (1) which corner sets does the split rule call two parts? **Needs:** 6.
  **Touches:** `geometry_clip_math.{h,test.cc}`. **Brief:** Design 3 helpers `ToTetrahedronCorner` to
  `CheckCellSplitBySolid`; 5 steps 2, 3, 8; port `liquid_boundary_geometry_math_3d.h:652-655, 767-847` (cell mode).
  Unit, `w = 0.1`: `ComputeCellVolumes, FlatSurfaceNoSolid_IsExactLayer` (`z - 0.037`: `0.1 * 0.1 * 0.037`, open 1e-3;
  1e-12), `FlatSurfaceAndSlantedSolid_MatchPrism` (solid `(x + z - 0.12) / sqrt(2)`: a 2D clip times 0.1),
  `AllSurfaceDistancesZero_HoldsNoLiquid`; `CheckCellSplitBySolid, TwoWetCornersSeparatedBySolid_IsSplit` (0 and 7 wet
  and open, six solid), `OneConnectedOpenPart_IsNone`. Rejects: a volume from the share of wet corners.
### Task 8: Add the liquid in each cell eighth
- [ ] **Kind:** numerics. **Review:** Opus: (1) does each clipped part go to the eighth it lies in? **Needs:** 7.
  **Touches:** `geometry_clip_math.{h,test.cc}`, `tests/pressure/cell_eighths_on_random_fields.test.cc`,
  `docs/glossary.md`. **Brief:** Design 3 helpers `ComputeCellEighthVolumes` to `ComputeLiquidCoveredOpenCentre`; 5 step
  3b. Unit, `w = 0.1`: `ComputeCellEighthVolumes, FlatSurfaceAtThreeQuarters_IsExact` (`z = 0.075`: low four 1.25e-4 m3,
  high four 6.25e-5; 1e-12), `ComputeLiquidCoveredSolid, FlatFloorUnderLiquid_CentreAndAreaExact` (solid `z - 0.02`,
  surface `z - 0.07`: area 0.01, centre (0.05, 0.05, 0.02)), `ComputeLiquidCoveredOpenCentre, EmptyPart_IsPieceCentre`.
  Functional: `ComputeCellEighthVolumes, SumEqualsFilledVolume` (500 seeded fields, 1e-15 `w^3`). Glossary:
  `liquid_covered`. Rejects: eighths by corner share.
### Task 9: Add surface curvature and its step limit
- [ ] **Kind:** numerics. **Review:** Opus: (1) recompute both step limits; (2) is the point order the glossary's?
  **Needs:** 5. **Touches:** `surface_tension.{h,test.cc}`, `docs/glossary.md`. **Brief:** Design 3 `surface_tension.h`
  (with `DistancesAtCurvaturePoints`), 5 steps 6, 7; Ruling 6; port `liquid_boundary_geometry_math_3d.h:667-729` (Y-up,
  x fastest: rotate). Unit: row "Step limit" `WaterAt35Millimetres_Is0p2165` (densities 0, 1000, sigma 0.0728, w 0.035;
  1e-4; exact 0.216487), `WaterAtOneMillimetre_Is1p0455e3`; `ComputeSurfaceCurvature, SphereDistances_AreTwoOverRadius`
  (R 8 w: 2 %; 16 w: 0.5 %), `PlaneDistances_AreZero` (`< 1e-12 / w`), `FlatField_IsSurfaceDirectionUnclear`;
  `ToCurvaturePointOffset, EighteenPointsByZThenYThenX`; `DistancesAtCurvaturePoints, Size_Is152Bytes`. Glossary:
  curvature points (design 9). Rejects: no `n (H n)` term (3/R).
### Task 10: Add the pressure law and the gas law of an air pocket
- [ ] **Kind:** numerics. **Review:** Opus: (1) recompute `K0` and the Tait stiffness at 1e7 Pa. **Needs:** 5.
  **Touches:** `pressure_law.h`, `air_pocket_math.h`, their `.test.cc`, `docs/glossary.md`. **Brief:** Design 3
  `pressure_law.h`, `ComputeAirPocketPressure` and its helpers, 5 step 12; port `main:liquid_eos.cc:27-85`,
  `liquid_cavity.cc:14, 24-41, 104-151` (no `frexp`). Plan decision: non-finite input `kBadInput`. Unit, 1000 kg/m3 and
  1500 m/s (`K0 = 2.25e9`): `SteadyStiffness_RoundTrip` (p in {-1e5, 0, 1e4, 1e7}: ratio `exp(-p / K0)`, density `1000 /
  ratio`, stiffness `K0`; 1e-13), `StiffensUnderPressure_RoundTrip` (`(1 + 7 p / K0)^(-1/7)`, `K0 + 7 p`),
  `InfiniteSoundSpeed_IsCannotBeSqueezed`, `CannotBeSqueezed_HasInfiniteStiffness`,
  `TaitBelowLowestPressure_IsOutOfRange` (`-K0 / 7`); row "Air pocket law" `HalfVolume_IsTwoToTheHeatRatio` ((1e-3,
  101325) at 5e-4) and `ComputeGasAmount, MergeOfTwoPockets_Adds` ((1e-3, 101325), (2e-3, 120000));
  `ComputeEquivalentRadius` (V `4 pi 0.02^3 / 3` = 3.35103e-5 m3: r 0.02 m, 1e-13 relative), `ComputeAirPocketStepLimit,
  MatchesFormula` (r 0.02, 1000, 101325, 1.4: 4.8474914e-4 s, 1e-7 relative). Glossary: pressure law, `bulk_stiffness`,
  gas amount. Rejects: Tait stiffness `K0`.
### Task 11: Add the coefficients of one pressure connection
- [ ] **Kind:** numerics. **Review:** Opus: (1) recompute the series density. **Needs:** 5. **Touches:**
  `cell_equation_math.{h,test.cc}`, `docs/glossary.md`. **Brief:** Design 3 `ConnectionCoefficients` and the helpers of
  steps 13, 14, 21; port `mac_pressure_3d_arithmetic.h:110-146, 174-245, 440-503`, no representability checks. Unit:
  `ComputeFaceDensity, SameDensity_IsThatDensity`, `SeriesOfTwo_IsDistanceWeighted` ((1000, 0.05, 800, 0.025): 2800/3,
  1e-15), `ComputeConnectionCoefficients, MatchDefinition` (0.25, 1, 0.75, 1: 4/3, 1/3), `ComputeSqueezeAllowance,
  InfiniteStiffness_IsZero`, `ComputeVelocityAfterPressure, PushesFromHighToLow` (`-(4/3)(1.375 - 1.75) = 0.5`),
  `ComputeVolumeErrorOfCell, CarriedPressureCancels`. Glossary: `face_density`, `velocity_per_pressure`,
  `flow_per_pressure`, `squeeze_allowance`, `volume_error`, `flow_imbalance`. Rejects: the jump with the wrong sign.
### Task 12: Add the pressure equation types and the free-solid inverse mass
- [ ] **Kind:** numerics. **Review:** Opus: (1) is every type device-safe? (2) is `G` symmetric to the bit?
  **Needs:** 11. **Touches:** `pressure_equation_types.h`, `free_solid_guide_math.h`, their `.test.cc`,
  `docs/glossary.md`. **Brief:** Design 3 the list at `pressure_equation_types.h` (Ruling 15) and
  `free_solid_guide_math.h`; Rulings 9, 20, 23. `ComputeGuidedInverseMass` ships the six axis columns: `G = diag(I /
  mass, inertia_at_start^-1)` by a Cholesky in a fixed loop order; mass not `> 0`, a value not finite or a pivot not
  `> 0`: `kBadInput`; `sizeof(GuidedInverseMass) == 288`. `ComputeGuidedSolidMotion` is the guided group's. Unit: row
  `SixAxisColumns_IsInverseMass` (box 0.1 m, 0.5 kg, inertia `R diag(8.3333e-4, 1.0e-3, 1.2e-3) R^T`, R 30 degrees
  about z; against the adjugate; 1e-14 of each block's largest entry), `MassZero_IsBadInput`, `Symmetric_ToTheBit`;
  `PressureEquationTypes, Sizes_AreMeasuredAndWritten`. Glossary: `reference_pressure`, `added_volume_rate`,
  `carried_pressure`. Rejects: a 6 x 6 inverse that is not symmetric.
### Task 13: Add the block sums every pressure total uses
- [ ] **Kind:** numerics. **Review:** Opus: (1) trace the hand case through partials and tree. **Needs:** 2, 5.
  **Touches:** `block_sums.{h,test.cc}`, `block_sums_steps.h`, `block_sums_cpu.cc`. **Brief:** Design 3 helpers of
  `block_sums_steps.h` and `block_sums.h`; 5 step 20; before every total that uses them. Unit: `ComputeTotalOfBlocks,
  TwoBlockPartials_AreAddedByTheTree` (block 0 `{1e16}`, block 1 `{-1e16, 1}`: 0; one running sum gives 1),
  `ComputeGroupTotals, GroupAcrossTwoBlocks_IsTreeOfItsPartials` (three groups, hand values), `EmptyGroup_IsZero`.
  Rejects: one running sum; one thread per group over its members.
### Task 14: Add the pressure memory estimate
- [ ] **Kind:** mechanical. **Review:** Sonnet, scoped to: one entry per buffer with `sizeof`, the working-buffer
  entries, the hand byte counts. **Needs:** 6, 9, 12. **Touches:** `pressure_buffers.h`,
  `pressure_memory_estimate.{h,cc,test.cc}`. **Brief:** Design 3 `BufferSizes`, `ComputeBufferBytes`,
  `BuildPressureMemoryEstimate` (one piece; Task 53 adds A18, Task 71 the batched layout); 6 arrays. Entries `pressure:
  <what>` (`kOneStepTry`, `kRunOn`, `sizeof`): corner distance liquid, solid; one-material corner and centre distances
  (copies `max_boundary_materials`); cell geometry, centre distance, distances at curvature points; face piece geometry;
  cell eighths, face piece centres (viscous only); material boundaries; cell equations, equation of cell, first equation
  of block; connections, offsets, pairs; ladder weights (copies 2); direct-solve factors (`max_direct_solve_values`,
  default `32 max_cells`); solve vectors (copies 7); labels, blobs, block partials; air pocket keys and order (16 per
  cell); guided inverse mass (288 per free solid, filled with `M^-1`), impulse sums (48); progress record (64). Sum and
  order buffers: one `kGivenCount` entry each, `bytes_each` 1, `given_count` their size at `max_cells / 64` values and
  `max_face_pieces` items. Unit: `ComputeBufferBytes, EqualsSumOfMemoryEstimate` (10 blocks, flags on and off, both
  `RunOn`), `WorkingBufferEntries_MatchBaseSizes`, `ViscousFlag_AddsEighthsAndCentres` (`640 * 96 + 2400 * 24`); row
  `BuildPressureMemoryEstimate, OnGpuEntries_CountedWithoutAGpu`. Rejects: packed sizes.
### Task 15: Build the pressure buffers from their estimate
- [ ] **Kind:** integration. **Review:** Opus: (1) do handed-out bytes equal the estimate per `where`? (2) are keys
  ordered up to 2^56 items? **Needs:** 14. **Touches:** `pressure_buffers.{h,test.cc}`, `pressure_buffers_cpu.cc`,
  `pressure_buffers_access.h`, `pressure_status_record.{h,test.cc}`. **Brief:** Design 3 `BuildPressureBuffers` (A58,
  `unique_ptr`), `pressure_status_record.h` (Ruling 25, 6 GPU failures). The build walks the entries in order; marks,
  build number 0; private accessors in `pressure_buffers_access.h`. Unit, 10 blocks: `OnCpu_WorkingBuffersMatchEntries`
  (sum 0 bytes, order `4 * 2400 + 8192`), `CellsNotAMultipleOf64_IsBadInput`; rows
  `IntoRunMemory_HandsOutExactlyTheEstimate` (one piece; Task 71 the batched case),
  `RunMemoryOneByteShort_IsOutOfMemory`; `PrivateForm_SizeMismatch_IsInternalFault`; `PressureStatusRecord,
  Size_Is16Bytes`; `ToPressureFailureKey, PlaceAboveTwoToThe24_KeepsItsOrder` (pass 3, cell place `2^24 + 5`, 1 detail:
  `3 * 2^56 + 2^24 + 5`; face place `2^30`, detail 7 of 18: item `18 * 2^30 + 7`),
  `ItemAtTwoToThe56_IsInternalFaultKey`, `DetailNotBelowDetailsPerPlace_IsInternalFaultKey`,
  `ItemProductOverflows_IsInternalFaultKey` (place 2^60 + 1, detail 0 of 16, wraps to 16: key `2^64 - 2`),
  `PassAt255_IsInternalFaultKey` (pass 255, place 0). Rejects: a skipped entry; a 32-bit place; an unchecked product.
### Task 16: Add the scenes the pressure tests share
- [ ] **Kind:** integration. **Review:** Opus: (1) does each grid hold the blocks its test says? (2) do ids follow add
  order? **Needs:** 15. **Touches:** `testing/pressure_scenes.{h,cc,test.cc}`. **Brief:** Design 7 "Where the tests
  live"; Rulings 4, 19. Each grid takes `RunOn` and returns `std::expected<grid::TestGrid, grid::GridFailure>`
  (`grid::BuildTestGrid`): `BuildBoxGrid(RunOn, Vec3 origin, double cell_width, grid::CellCoord cell_count)`,
  `BuildTwoLevelGrid(RunOn, origin, small_cell_width, big_cell_count, contact::DomainBox split_box)` (big cells centred
  in the box split; negative origins), `BuildTallBoxGrid(RunOn, cell_width, cell_count)`; `CountBlocksInLargestLayer`;
  `BuildCellEighthParticles(RunOn, grid, z_limit, materials)` (8 per cell below the limit at `+-w/4`, the cell's
  `size_level`, ids from add order, grouped); `PressureBuffersHeld` (`run_memory`, optional `cpu_run_memory`,
  `std::unique_ptr<PressureBuffers> buffers`), `BuildHeldPressureBuffers(sizes, run_on)`; `ToFieldWords` of the failure,
  geometry, equation types and their arrays over a range. Unit: `BuildTwoLevelGrid, SplitBox_GivesBothLevels`,
  `BuildTallBoxGrid, EightByEightBySixtyFour_Has64Blocks` (largest layer 4), `BuildCellEighthParticles, EightPerCell`,
  `ToFieldWords, PaddingDiffers_FieldsEqual`.
### Task 17: Add the open-sea wave
- [ ] **Kind:** numerics. **Review:** Opus: (1) does the bisection bracket hold the root? **Needs:** 0, 2, 5.
  **Touches:** `open_sea_math.{h,test.cc}`, `open_sea.{h,test.cc}`, `open_sea_cpu.cc`. **Brief:** Design 3 `open_sea.h`
  and `open_sea_math.h` helpers (`OpenSeaWaveAtPoint` too), 5 E; port `main:ocean_boundary_3d.cc:14-140` (Z-up). Plan
  decision: `ReadyOpenSea` copyable, with a `StokesWave`. Unit: row "Open sea" `ComputeWaveNumber, SatisfiesDispersion`
  (depth 0.5, period 1.2, g 9.81: 1e-10); `ComputeRelaxationWeight, ZoneEdges` (0; x 1, rate 2, dt 0.01: `1 -
  exp(-0.02)`); `ComputeOpenSeaWave, ZeroHeight_IsStillWaterAtRest`, `SmallHeight_IsFirstOrderWave` (height 1e-6, depth
  0.5, period 1.2: surface `0.5 + 0.5e-6 cos(k x - omega t)`, horizontal velocity `(H/2) omega cosh(k (z + d)) / sinh(k
  d) cos(...)`, 4 positions x 3 times, `k` by the test's bisection, 1e-9 of the amplitude); `BuildOpenSea,
  SecondHarmonicTooLarge_IsBadInput` (above 0.25), `DirectionNotHorizontal_IsBadInput`. Rejects: the deep-water `k`.
### Task 18: Relax face velocities in the open-sea zones
- [ ] **Kind:** device. **Review:** Opus: (1) zone position along the side's axis? **Needs:** 16, 17. **Touches:**
  `open_sea.h`, `open_sea_relaxation_{cpu.cc,steps.h}`, `open_sea.relaxation.test.cc`, device files of
  `open_sea_relaxation` (header `open_sea.relaxation`). **Brief:** Design 3 `ApplyOpenSeaRelaxation`, 5 E; port
  `ocean_boundary_3d.cc:142-156, 184-221`. Unit, `BuildBoxGrid` 8 x 1 x 1 of 0.1 m at x 0, open sea `kLeft`, outlet
  `kRight`, zones 0.2: row "Open sea" `FaceAtZonePositionOne_IsLerpToWave` (rate 3, dt 0.01, 1e-13),
  `OutletFace_PullsTowardRest`, `FaceOutsideZones_IsUnchanged`, `ZeroRate_TurnsZoneOff`,
  `VelocityOfOtherGridVersion_IsWrongGridVersion`; device files (1e-12 scale). Rejects: X zones for `kFront`.
### Task 19: State which corner places a range writes
- [ ] **Kind:** definition. **Review:** Opus: (1) is the reference independent of the rule (no fill driven by cells)?
  (2) complete (border blocks, another size level, two blocks)? **Needs:** 16. **Touches:**
  `testing/corner_places_reference.{h,cc,test.cc}`. **Brief:** Design 3 `SurfaceDistances::at_corners`, 4 "From the grid
  as built". Reference: for every block of a piece (range and border) and each of its 125 lattice places,
  `grid::ComputeCornerPosition` and the function there; `FindFirstCornerDifference(expected, actual, piece, whole)`
  matches places by position. Unit, `BuildTwoLevelGrid` 4 x 4 x 4 big cells of 0.1 m split in `[0.2, 0.4)^3`, range one
  block, plane `z = 0.23`: the reference agrees with the whole grid everywhere; "cells of the range only" misses a
  corner kept in a border block; "same size level only" misses one. Tasks 21 and 22 (`BuildSolidFromFunction`) pass it.
### Task 20: State which cells get curvature points
- [ ] **Kind:** definition. **Review:** Opus: (1) is the reference independent of `FindFacePieces`? (2) complete (size
  steps both ways, a grid edge, one-material fields)? **Needs:** 16. **Touches:**
  `testing/curvature_cells_reference.{h,cc,test.cc}`, `tests/pressure/curvature_cells_on_random_grids.test.cc`.
  **Brief:** Design 3 `around_surface_cells`, 5 steps 1b, 6. Rule (plan decision): all liquids, centre `< 0` with a face
  piece's other cell, or a grid edge, at `>= 0`; one material with `surface_tension_max > 0`, every cell with `|centre|
  < 2` widths. Reference from `grid::GeometricGrid` boxes: two cells touch when their boxes share a face of positive
  area; an outer box face is a grid edge. Unit: a sphere `R = 0.15` centred on a size step; functional the first 100 of
  `BuildShuffledRandomGrids()`, plane `z = 0.37 h`; the checker names "same size level only" and "six neighbours by
  coordinate". Task 21 passes it.
### Task 21: Compute the distance to the liquid surface from particles
- [ ] **Kind:** numerics. **Review:** Opus: (1) trace a coarse cell's corner to its particle and radius; (2) is the
  check order transfer's? **Needs:** 9, 19, 20. **Touches:** `liquid_surface.h`, `distance_to_surface_{cpu.cc,steps.h}`,
  `liquid_surface.distance.test.cc`, `tests/pressure/distance_to_surface_sets.test.cc`. **Brief:** Design 3
  `liquid_surface.h` through `ComputeDistanceToSurface`, and `SolidCoverage`; 5 steps 1, 1b, 6; Rulings 2, 6, 11. Checks
  in the design's order; geometry mark 0 before the liquid field's first write. `radius_p =
  particle_radius_in_cell_widths * ComputeCellWidth(frame, size_level)` (one product); cap at the stored level's width;
  the 27 `same_size_level_blocks` plus `bigger_block` and `smaller_blocks`; corners by Task 19, points by Task 20. Unit,
  `BuildBoxGrid` 8^3 of 0.05 m, lattice in `z < 0.2`, radius 0.25 widths: `OneParticle_IsDistanceMinusRadius`,
  `FarFromParticles_IsCappedAtTwoWidths`, `UncountedMaterial_IsNotRead`,
  `OneMaterialField_LeavesAllLiquidsFieldUntouched`, `MoreMaterialFieldsThanBuffers_IsBadInput`,
  `SurfaceTensionZero_HasNoCurvaturePoints`, `RadiusInWidthsNotPositive_IsBadInput`,
  `ParticleMovedAfterGrouping_IsParticlesNotGrouped`, `PrivateForm_PositionOutsideGrid_IsInternalFault`; row
  `ParticlesSizedToTheirCell_NoAirInsideCoarseCells`. Functional: Tasks 19, 20 checks;
  `ParticleOrderPermuted_SameFields`. Rejects: one radius in metres (`+0.0183012702`).
### Task 22: Add analytic surfaces and solids to the pressure scenes
- [ ] **Kind:** integration. **Review:** Opus: (1) does `BuildSolidFromFunction` write every lattice place?
  **Needs:** 21. **Touches:** `testing/pressure_scenes.{h,cc,test.cc}`. **Brief:** Plan decisions: `SurfaceArrays`
  (`.distances()`) and `BuildSurfaceFromFunction(grid, double (*)(Vec3, const void*), const void*,
  surface_tension_max)`; `SolidArrays` (`.coverage()`) and `BuildSolidFromFunction(grid, distance, normal_velocity,
  context)`; `DistanceToOpenTopBox`; `SnapshotArrays`, `BuildEmptySnapshot(grid, step_duration, step_try)` (all
  `kSolid`). Planes and spheres are test inputs (design 5 step 1). Unit: `PlaneAtCorners_IsExact`,
  `OpenTopBox_WallsAreZero`, `EveryLatticePlaceWritten` (Task 19's checker).
### Task 23: Compute the distance to the surface on the GPU
- [ ] **Kind:** device. **Review:** Opus: (1) is the same-bits promise true? **Needs:** 21. **Touches:**
  `distance_to_surface_{cpu.cc,steps.h}`, `liquid_surface.h`, device files of `distance_to_surface` (header
  `liquid_surface.distance`). **Brief:** One thread per corner, centre and point (keys `kPassCorners` 1, `kPassCentres`
  2, `kPassCurvaturePoints` 3 with 18 details per cell); points compacted in cell order by `BuildGroupsByDestination`
  with `order_buffers`. Plan decision: same bits unless NaN (minima of exact differences and `math::Length`), stated in
  the docstring. Device files over Task 21's scenes; `gpu` by `CheckSameBitsOrBothNaN`.
### Task 24: Find the liquid cells and the open area of every face piece
- [ ] **Kind:** numerics. **Review:** Opus: (1) trace a size-step piece through areas, distance; (2) mark 0 on failure?
  **Needs:** 7, 22. **Touches:** `liquid_surface.{h,test.cc}`, `liquid_surface_{cpu.cc,steps.h}`,
  `geometry_snapshot.{h,cc,test.cc}`, `tests/pressure/liquid_surface_geometry.test.cc`. **Brief:** Design 3
  `LiquidSurfaceInputs`, `FindLiquidSurface`, `ToGeometrySnapshotOnProcessor`; 5 steps 2-5, 8; port
  `main:liquid_boundary_geometry_3d.cc:765-1072, 1077-1286` (no obstacles, freezes, override). Decisions: `kLiquid`
  (centre `<0`, filled `>0`), else `kSolid` (open 0), else `kAir`; an open grid edge is `kLiquidToAir` (share 1, half
  width); `kLiquidToSolid` for a `kSolid` cell or open 0. Unit, `BuildBoxGrid` 4^3, 0.1 m:
  `SolidOfOtherGridVersion_IsWrongGridVersion`, `StepTryZero_IsBadInput`, `ThinSolidWallInCell_IsCellSplitBySolid`,
  `SolidVolumeRate_IsBlockedAreaTimesNormalVelocity`, `PrivateForm_FacePlacePastTheGrid_IsInternalFault`, Focus 3 (H
  centre+1e-9); `ToGeometrySnapshotOnProcessor, PointsAtTheSnapshotArrays` (viscous null). Functional, both: row
  "Clipping, flat surface" (`FlatSurface_VolumesAndAreasExact` H 0.137, `FlatSurfaceSlantedSolid_MatchesPolyhedra`,
  `BigFace_EqualsSumOfItsFourPieces`), `AllZeroMask_IsNoLiquid`, Focus 5. Rejects: big face cut on other diagonal.
### Task 25: Add surface curvature to the liquid snapshot
- [ ] **Kind:** numerics. **Review:** Opus: (1) is the limit the smallest over surface cells? **Needs:** 24.
  **Touches:** `liquid_surface_{cpu.cc,steps.h}`, `liquid_surface.test.cc`,
  `tests/pressure/liquid_surface_curvature.test.cc`. **Brief:** Design 5 steps 6, 7. Plan decision: `rho_low + rho_high`
  is `0 + lightest_density`. Unit: `StepLongerThanLimit_IsStepTooLongForSurfaceTension` (magnitude the step, limit the
  limit), `FlatDistanceAtSurfaceCell_IsSurfaceDirectionUnclear`; functional, sphere R 8 w, w 1 mm, centre a corner plus
  (0.3, 0.1, 0.2) w, sigma 0.0728, 1000: `SphereSurfaceCells_CurvatureNearTwoOverRadius` (2 %; others 0),
  `StepLimit_IsSmallestOverSurfaceCells` (+infinity at sigma 0). Rejects: the limit over all cells.
### Task 26: Add the liquid in each cell eighth for viscous scenes
- [ ] **Kind:** numerics. **Review:** Opus: (1) is the world centre the low corner plus the offset? **Needs:** 8, 24.
  **Touches:** `liquid_surface_{cpu.cc,steps.h}`, `liquid_surface.test.cc`. **Brief:** Design 5 step 3b; row "Cell
  eighths and centres", both grids, the stage over one block: `CellEighths_SumToFilledVolume` (H 0.013, 0.05, 0.087 in a
  0.1 m cell, slanted solid; Task 8's clip, 1e-12), `CoveredCentresAndArea_Exact`,
  `WithoutViscosity_EighthsAndCentresNull`. Rejects: centres in cell coordinates.
### Task 27: Find the liquid surface on the GPU
- [ ] **Kind:** device. **Review:** Opus: (1) are the count and limit block reductions then an integer sum and an exact
  minimum? **Needs:** 23, 25, 26. **Touches:** `liquid_surface_{cpu.cc,steps.h}`, device files of `liquid_surface`.
  **Brief:** Design 6: clip cells, clip pieces, eighths and centres, curvature, one GPU function each, the CPU half in
  that order (keys `kPassClipCells` 1 to `kPassCurvature` 5, design 3). Device files over Tasks 24 to 26 scenes, phase
  by phase; `gpu` adds `OnGpuFailure_ReportsTheCpuFailure`.
### Task 28: Find the boundary between two liquids that do not mix
- [ ] **Kind:** numerics. **Review:** Opus: (1) trace a crossed piece's `low_share`, density and curvature sign.
  **Needs:** 2, 12, 25. **Touches:** `material_boundary.{h,test.cc}`, `material_boundary_{cpu.cc,steps.h}`,
  `testing/pressure_scenes.{h,cc}`, `tests/pressure/material_boundary_shapes.test.cc`. **Brief:** Design 3
  `material_boundary.h`, 5 step 1b; port `main:liquid_eos_sensor_3d.cc:289-435`,
  `liquid_boundary_geometry_3d.cc:1175-1235`. Scenes gain `BuildTwoLiquidSurfaces(grid, boundary_height, top_height)`.
  Oil (800, material 1) over water (1000, material 0) in a closed box 0.4 x 0.4 x 0.8: `BuildBoxGrid` w 0.05 (1,024
  cells) and `BuildTwoLevelGrid` 4 x 4 x 8 big cells of 0.1 m split in `[0, 0.4) x [0, 0.4) x [0.1, 0.4)` (464 cells).
  Oil drop grids, both origin (0, 0, 0) (Tasks 51, 74 reuse them): `BuildBoxGrid` 24 x 24 x 32 of 0.0125 m (18,432
  cells, 8 block layers of 36 blocks), `BuildTwoLevelGrid` 12 x 12 x 16 big cells of 0.025 m split in `[0.025, 0.275)^2
  x [0.075, 0.325)` (8,000 + 1,304 = 9,304 cells); water fills the box, oil the sphere R 8 w = 0.1 m at (0.15, 0.15,
  0.2). Unit: `LiquidsApart_IsEmpty`, `FieldsOfOtherGridVersion_IsWrongGridVersion`, `StaleGeometry_IsWrongStageOrder`;
  functional: `FlatBoundary_LowShareExact` (z 0.2375: 0.25, 1e-12, curvature 0), `OilDrop_CurvatureTwoOverRadius` (2 %,
  positive for an oil low cell), `CrossedPieces_ReturnedInFaceOrder`. Rejects: no flip for a water low cell.
### Task 29: Find the boundary between two liquids on the GPU
- [ ] **Kind:** device. **Review:** Opus: (1) is the compaction in ascending piece order? **Needs:** 27, 28.
  **Touches:** `material_boundary_cpu.cc`, device files of `material_boundary`. **Brief:** One thread per piece
  (`kPassCrossedPieces` 1), crossed ones compacted by `BuildGroupsByDestination`. Device files on Task 28's scenes.
### Task 30: Find air pockets and what became of their gas
- [ ] **Kind:** numerics. **Review:** Opus: (1) do labels give the smallest index for any schedule? (2) trace a split
  bubble's gas shares. **Needs:** 10, 13, 24. **Touches:** `air_pockets.{h,test.cc}`, `air_pockets_cpu.cc`,
  `label_propagation.{h,test.cc}`, `docs/glossary.md`. **Brief:** Design 3 `air_pockets.h` and the `label_propagation.h`
  helpers, 5 steps 9 to 12; port `liquid_air_components.cc:36-122, 124-201`, `liquid_cavity.cc:45-80, 153-304`. Pocket
  volumes: per-group totals. Plan decisions: the domain top is marked in `grid_edge_is_open_to_sky`; overlap uses the
  new `air_volume` of matching cells; tracked gas stored at atmosphere pressure; a new enclosed resolved pocket takes
  `next_blob_id++`; `kStepTooLongForAirPocket` above the new limit. Unit, 8^3 of 0.05 m: row "Air pocket classes"
  (`ClosedBubble_IsEnclosed` 3^3, `BubbleUnderOpenTop_IsVented`, `BubbleBesideMissingBlock_IsUnknownFrontier`,
  `SplitBubble_LargerPartKeepsBlobId`), `TrackedGasReachesFrontier_IsAirPocketFateUnknown`,
  `TrackedGasCells_BelongToNoPocket`, `SmallPocket_IsNotResolvedAndAtAtmosphere`, `MorePocketsThanStorage_IsBadInput`,
  `StaleGeometry_IsWrongStageOrder`, `PrivateForm_LabelPastTheGrid_IsInternalFault`, `ApplySmallestLabel,
  AnySchedule_GivesSmallestIndexOfEachSet`. Glossary: blob, air pocket, unknown frontier, `blob_id`, `BlobHistory`,
  vented, enclosed. Rejects: labels in visiting order.
### Task 31: Find air pockets on the GPU
- [ ] **Kind:** device. **Review:** Opus: (1) does propagation stop on a pass that changes nothing? **Needs:** 27, 30.
  **Touches:** `air_pockets_{cpu.cc,steps.h}`, device files of `air_pockets`. **Brief:** Design 6: passes with a device
  flag; overlaps by `BuildStableOrder` on `(old << 32) | new`, one thread per pair; the list copied to `pocket_storage`
  for the history. Device files on Task 30's scenes.
### Task 32: Connect the liquid cells of the pressure equations
- [ ] **Kind:** numerics. **Review:** Opus: (1) trace each air end's reference. **Needs:** 2, 11, 13, 28, 30.
  **Touches:** `pressure_equations.{h,test.cc}`, `pressure_equations_{cpu.cc,steps.h}`,
  `testing/pressure_scenes.{h,cc}`. **Brief:** Design 3 `pressure_equations.h` (CPU only), `ComputeEquationIndexes`, 5
  step 13; port `mac_pressure_3d_system.cc:279-473`. Scenes gain `EquationSceneArrays` (`.inputs(grid, snapshot)`),
  `BuildHydrostaticColumn` and `BuildMixedSizeScene(RunOn, big_cell_count, height_offset h)`, design 7's "mixed-size
  case with solids": `BuildTwoLevelGrid`, big cells of 0.1 m split in `[0.2, 0.4)^2 x [0.2, 0.4 + h)`, liquid below z
  `0.33 + h`, solid `(x + z - 0.12 - h) / sqrt(2)`, density 1000, a free solid of Task 12's mass and inertia with 3 hand
  pushes; "the mixed-size scene" is `({4, 4, 4}, 0)`. Unit: Review Focus 4 (gas 300 Pa, enclosed resolved pocket 200,
  vented pocket, grid edge: 300, 200, 0, 0, each plus sigma curvature), `MaterialBoundaryEntry_SetsJumpAndSeriesDensity`
  (0.3, 0.03, 2: jump -0.06), `CellWithoutParticles_TakesNeighbourDensity`, `NonFiniteDensity_IsBadInput`,
  `ConnectionsOrderedByFacePiece`, `PrivateForm_ConnectionEndPastTheGrid_IsInternalFault`; row `ComputeEquationIndexes,
  MatchesBuild` (the mixed-size scene and a `kGas` copy). Rejects: pocket before gas.
### Task 33: Build the pressure equation of every liquid cell
- [ ] **Kind:** numerics. **Review:** Opus: (1) is the term order the design's? (2) trace one push through `G`.
  **Needs:** 10, 32. **Touches:** `pressure_equations_{cpu.cc,steps.h}`, `pressure_equations.test.cc`,
  `tests/pressure/equations_symmetric_and_positive.test.cc`. **Brief:** Design 5 steps 14, 15 (unguided `G` from Task
  12, once per build, 288 B per solid); port `mac_pressure_3d_arithmetic.h:263-313`. Unit: row "Pressure law"
  `InfiniteStiffness_SameFieldsAsCannotBeSqueezed`, `BulkStiffnessNotPositive_IsPressureLawOutOfRange`,
  `FreeSolidsMismatch_IsBadInput` (index past the list, mass 0, motion before pressure of size 5); functional row
  `SymmetricAndPositive` (the mixed-size scene, 20 random pairs, 1e-12). Rejects: the free-solid term without inertia.
### Task 34: Report the volume a sealed blob cannot absorb
- [ ] **Kind:** numerics. **Review:** Opus: (1) are blob totals per-group partials? (2) trace the sealed check's
  magnitude. **Needs:** 33. **Touches:** `pressure_equations.h`, `pressure_equations_{cpu.cc,steps.h}`,
  `pressure_equations.blobs.test.cc`. **Brief:** Design 3 `ApplyAddedVolumeRate`, `ComputeBlobOfCell`, 5 step 16; port
  `mac_pressure_3d_arithmetic.h:326-399` without the pin; labels by `label_propagation.h`, joined through connections
  and a shared free solid. Unit, full box 4^3 of 0.1 m: rows `SealedBlobOneSidePushedIn_IsVolumeMismatch` (U 0.1: 0.016,
  limit `2e-5 * 0.064`), `SealedBlobCheck, WhenRatesApplied` (rates -0.016 pass, zero fail), `ComputeBlobOfCell,
  TwoBodiesOfWaterAndAChamber`, "Errors" `TwoBadCells_LowerCellReported` (NaN carried in cells 70 and 5: cell 5; the
  earlier equations then give `kWrongStageOrder`); `BlobClasses`. Rejects: a blob total by one running sum.
### Task 35: Build the pressure equations on the GPU
- [ ] **Kind:** device. **Review:** Opus: (1) is the equation index a prefix sum over per-block counts? **Needs:**
  31, 34. **Touches:** `pressure_equations_{cpu.cc,steps.h}`, device files of `pressure_equations`. **Brief:** Design
  6: `ComputeExclusivePrefixSum`, `BuildGroupsByDestination` (`order_buffers`), labels by propagation, blob partials
  by `block_sums_steps.h`. Device files on Tasks 32 to 34 scenes, with `ApplyAddedVolumeRate`, `ComputeBlobOfCell`.
### Task 36: Add the volume correction rate
- [ ] **Kind:** device. **Review:** Opus: (1) each bisection summed per group? **Needs:** 35. **Touches:**
  `volume_correction.{h,test.cc}`, `volume_correction_{cpu.cc,steps.h}`, device files of `volume_correction`. **Brief:**
  Design 3 `ComputeVolumeCorrectionRate`, 5 step 17; port `liquid_eos_sensor_3d.cc:437-456, 458-569`. Plan decision:
  sealed blobs from the snapshot. Unit: `OneCell_IsLogRatioOverDuration` (target 1, sensed 1.01, 0.5 s: `filled_volume
  (-ln 1.01 / 0.5)` added; clamped), `SealedBlob_SumsToZero` (full box 4^3 of 0.1 m, sensed 1.01 below z 0.2 (32 cells),
  1 above, target 1; `1e-12 sum |rate|`), `StaleGeometry_IsWrongStageOrder`; device files. Rejects: an unclamped shift.
### Task 37: Carry the committed pressure along the flow
- [ ] **Kind:** device. **Review:** Opus: (1) is the back point's value linear between 8 centres? **Needs:** 16.
  **Touches:** `carried_pressure.{h,test.cc}`, `carried_pressure_{cpu.cc,steps.h}`, device files of `carried_pressure`.
  **Brief:** Design 3 `ComputeCarriedPressure`; port `main:liquid_substep_3d_staging.cc` near line 77. Plan decision:
  centre velocity the mean of two faces per axis (pieces by area), back point `centre - dt u`, trilinear on the 8
  same-size centres. Unit: `ZeroVelocity_IsCommitted`, `UniformVelocityLinearPressure_IsExact` (`3 x + 2 z`, u (0.1, 0,
  0), dt 0.5: `p(x - 0.05)`, 1e-12), `NoCommittedValue_KeepsOwnOrFallback`; device files. Rejects: the forward point.
### Task 38: Expose the pressure pieces the joint solve reuses
- [ ] **Kind:** numerics. **Review:** Opus: (1) is each `GivenTerms` form the design's comment? **Needs:** 34.
  **Touches:** `flow_imbalance.{h,test.cc}`, `coupled_solve_pieces.{h,test.cc}`, `solve_pieces_{cpu.cc,steps.h}`.
  **Brief:** Design 3 the forms without a blob buffer of `ComputeFaceInertia`, `ComputePressurePush`, `ApplyPressure`,
  `ComputeFlowImbalance`, `GivenTerms`, `ComputeVolumeError`, `ComputeOwnWeight`, `ComputeStartPressure`,
  `ComputeWasSolved`. Unit, on one cell (`BuildBoxGrid` 1 x 1 x 1 of 1 m) and the mixed-size scene: row
  `ComputeFlowImbalance, OneFaceInflow_IsPositive` (1e-15); `IsAreaDistanceDensity`, `LeftOut_IgnoresReferenceAndJump`,
  `EqualsPushOverInertia`, `LeftOut_IsOpenFlowMinusSqueeze`, `NullScale_EqualsCellEquationOwnWeight`,
  `CarriedInEquationCellsZeroElsewhere`, `MarksConnectedPiecesAndEquationCells` (every place written),
  `StaleEquations_IsWrongStageOrder`. Rejects: `kLeftOut` keeping reference pressures.
### Task 39: Add the one stop rule of every pressure solve
- [ ] **Kind:** numerics. **Review:** Opus: (1) does the check read only the velocity? **Needs:** 38. **Touches:**
  `pressure_solve.h`, `flow_imbalance.h`, `coupled_solve_pieces.{h,test.cc}`, `solve_pieces_{cpu.cc,steps.h}`,
  `flow_imbalance.check.test.cc`, `testing/pressure_scenes.{h,cc}`, `docs/glossary.md`. **Brief:** Design 3
  `SolveSettings`, `FlowImbalanceReport` (this task creates `pressure_solve.h` with these two), `CheckFlowImbalance`,
  `ApplyZeroMeanToSealedBlobs`, `ApplyPressureOffset`; 5 steps 16, 21. Scenes gain `BuildTwoCellFixture(int fixture)` of
  row "Two cells" (`main:docs/adaptivity/native-pressure-boundaries.md`, `adaptive-pressure-graph-inputs.md`):
  `BuildTwoLevelGrid` 2 x 1 x 1 big cells of 1 m, the second split; L the big cell (V 1), S the small cell at (2, 0, 0)
  (V 0.125); density 1, dt 1. Fixture 1: L-S piece open 0.25, distance 0.75; S low-Y edge piece 0.25, open 0.125,
  distance 0.25, solid rate +0.0625, reference 1 Pa; L low-X piece open 0, solid rate +0.125. Fixture 2: as 1, but the
  L-S piece open 0.125 with solid rate +0.0625 (into S), the S edge open 0.25 with no solid rate, no L low-X piece, L
  added rate 0.09375. Unit: row "Check is independent" `WrongPressure_ReportsHandComputedError` (fixture 1, p (1.7,
  1.4), every field by hand, 1e-12), `JumpPresent_AddsNormLimit`, `VolumeWeightedMeanIsZero`,
  `SealedMeanEqualsCarriedMean`. Glossary: `equation_error`. Rejects: a report from the solver's running error.
### Task 40: Run the pressure pieces on the GPU
- [ ] **Kind:** device. **Review:** Opus: (1) are totals through `ComputeTotalOfBlocks`? **Needs:** 35, 39. **Touches:**
  `solve_pieces_{cpu.cc,steps.h}`, device files of `solve_pieces` (header `coupled_solve_pieces`). **Brief:** Per-face,
  per-cell functions over `cell_equation_math.h`. Device files on the mixed-size scene, all of Tasks 38, 39.
### Task 41: Build the pressure ladder by size level
- [ ] **Kind:** numerics. **Review:** Opus: (1) trace a merge at negative coordinates; (2) are rung 1's members in one
  block? **Needs:** 34. **Touches:** `pressure_ladder.{h,test.cc}`, `pressure_ladder_{cpu.cc,steps.h}`,
  `tests/pressure/ladder_on_random_grids.test.cc`. **Brief:** Design 3 `BuildPressureLadder`, `max_direct_solve_values`,
  5 step 18 (layout, both modes); Ruling 26; port `mac_pressure_3d_multigrid.cc:102-165` with the size-level rule. Plan
  decisions: rung 0 weights `flow_per_pressure connection_scale`, free solids out; key passes on merged `CellId.value`
  then `blob_index`; smallest level's siblings first, level 0 by `cell_coord / 2` with a floor; terminal at 32 or fewer;
  rung 1 per block (`ComputeExclusivePrefixSum`), rungs 2+ by two `BuildStableOrder` passes; room by ascending first
  cell, `m * m` doubles per terminal blob (`m` its coarse cells, less the grounded one of a `kSealed` blob). Unit: row
  "Ladder" `CoarseEqualsMergeOfFineOfSpread` (two-level, two blobs, 1e-12), Review Focus 2 (origin (-0.8, -0.8, -0.8),
  coords -3..2), `MergeNeverCrossesABlob`, `SmallestLevelMergesFirst`, `StaleEquations_IsWrongStageOrder`, rows
  `BlobOfTwentyEquations_...`, `DirectSolveRoomFull_...` (three 10-cell drops touching air, room 250; comment: `100 +
  100 <= 250 < 300`); functional row `FirstRungMembersShareOneBlock` (the first 100 of `BuildShuffledRandomGrids()`, two
  blobs each (liquid at centre x < 1 or > 2 m); against a test-side sort). Rejects: truncating `/ 2`.
### Task 42: Add one pass down and up the pressure ladder
- [ ] **Kind:** numerics. **Review:** Opus: (1) is the sealed total removed first and the mean last? **Needs:** 41.
  **Touches:** `pressure_ladder.h`, `pressure_ladder_{cpu.cc,steps.h}`, `pressure_ladder.pass.test.cc`,
  `tests/pressure/ladder_preconditioner.test.cc`. **Brief:** Design 3 `ApplyPressureLadder`, 5 step 18; port
  `mac_pressure_3d_multigrid.cc:167-214`, `mac_pressure_workspace_3d.cc:299-398`, all `double`. Plan decision: zero
  guess, Jacobi down, gather, Cholesky of each terminal blob (a `kSealed` blob's first coarse cell grounded and
  dropped), spread, Jacobi up; beyond the room a Jacobi pass each way; one-to-one blobs not smoothed at rung 0. Unit
  `ScaleOne_EqualsLadderSolvePressureBuilds`, `ThirtyTwoCellBlob_IsSolvedExactly` (1e-12); functional row "Ladder as
  preconditioner" (scale in `[0.1, 1]`, 1e-12). Rejects: the mean removed without the input total.
### Task 43: Build and apply the pressure ladder on the GPU
- [ ] **Kind:** device. **Review:** Opus: (1) is each coarse cell one thread over fixed members? (2) how large is the
  direct-solve frame? **Needs:** 40, 42. **Touches:** `pressure_ladder_{cpu.cc,steps.h}`, device files of
  `pressure_ladder`. **Brief:** Rungs built on the device (sort with `order_buffers`), one thread per terminal blob,
  none on the CPU. Device files on Task 41's two-level case for both functions.
### Task 44: Solve for the pressure of scenes without viscosity
- [ ] **Kind:** numerics. **Review:** Opus: (1) trace one iteration's `rz`, `dq` and the sealed correction; (2) is the
  progress read before the first iteration? **Needs:** 39, 42. **Touches:** `pressure_solve.{h,test.cc}`,
  `pressure_solve_{cpu.cc,steps.h}`, `tests/pressure/pressure_solve_cases.test.cc`. **Brief:** Design 3 `SolvedArrays`,
  `SolveResult`, `SolvePressure` (mark 0 first, the equations' try on success), 5 steps 19 to 21; port
  `mac_pressure_workspace_3d.cc:462-659`, `mac_pressure_3d_multigrid.cc:341-357`. Unit, row "Two cells" on Task 39's
  fixtures (`main:native/tests/test_mac_pressure_3d_system.cc:52-120, 255-360`; 1e-9):
  `TwoCellsExteriorPressureAndSolidFlow` (fixture 1: p (1.75, 1.375), +0.5, -1.5),
  `TwoCellsAddedRateAndBlockedInteriorPiece` (fixture 2: (1.28125, 1.09375), +0.25, -0.375); row
  `CancelSet_ReturnsCancelled`; `ZeroIterationsAllowed_IsNotConverged`, `OutputsOfOtherGridVersion_IsWrongGridVersion`.
  Functional: row `LinearPressureInSealedCube` (`[-1, 1]^3`, w 0.25 and two-level 0.5 below x 0.5, dt 0.5, density 2, X
  pieces 0.1875: 2e-5 1/s, 1e-4 Pa), Review Focus 1 (1e5 Pa), row `FreeSolidRankOne_DqEqualsDirectProduct` (the
  mixed-size scene, 10 random d, 1e-12). Rejects: no restart from the true error.
### Task 45: Solve for the pressure on the GPU
- [ ] **Kind:** device. **Review:** Opus: (1) do `rz`, `dq` and step sizes stay on the device? **Needs:** 43, 44.
  **Touches:** `pressure_solve_{cpu.cc,steps.h}`, device files of `pressure_solve`. **Brief:** Design 6: the progress
  record (iteration, finished flag, `PressureFailure`, `rz`, `dq`) read every 8 iterations; every function returns on
  the finished flag. Device files on Task 44's cases (solve bounds); `gpu` adds `OnGpuCancel_ReturnsCancelled`.
### Task 46: Test the validity marks across the pressure stages
- [ ] **Kind:** integration. **Review:** Opus: (1) which reader reports what for mark 0, another try, another build?
  **Needs:** 36, 44. **Touches:** `tests/pressure/validity_marks_across_stages.test.cc`. **Brief:** Rulings 2, 18, 20;
  functional, `BuildBoxGrid` 8^3: rows `FindLiquidSurface, FailedCall_LaterReadersAreWrongStageOrder` (a success, then
  `kCellSplitBySolid`; the old snapshot to `FindAirPockets`, `BuildPressureEquations`, `ComputeEquationIndexes`,
  `FindMaterialBoundaries`, `ComputeVolumeCorrectionRate`; a snapshot of try 0; a failed liquid-field
  `ComputeDistanceToSurface`) and `SolvePressure, FailedSolve_MarkIsZero` (`max_iterations` 1, then a success);
  `StaleEquations_EveryPieceIsWrongStageOrder`, `OtherGridVersion_IsWrongGridVersion`. They pass on arrival; a failure
  is a finding for the owning task. Rejects: `kWrongGridVersion` after a failed build.
### Task 47: Count the GPU stack of the pressure functions
- [ ] **Kind:** device. **Review:** Opus: (1) is the entry the largest frame of every pressure GPU function? **Needs:**
  18, 29, 36, 37, 45. **Touches:** `pressure_memory_estimate.{h,cc,test.cc}`, `pressure_buffers_cpu.cc`,
  `pressure_memory_estimate.no_gpu.test.cc`, `tests/pressure/pressure_stack_on_gpu.test.cc`. **Brief:** Design 3
  `BuildPressureStackEstimate`. One `kDriverStack` entry, `bytes_each` the largest `k<Op>StackBytes` so far, nothing for
  `kCpu`; `BuildPressureBuffers` reserves it (as `ReserveParticlesToGridStackOnGpu`). Tests: `OnCpu_CountsNothing`;
  `no_gpu` `OnGpuWithoutAGpu_IsRunOnCallFailed`; `gpu` `EveryFunctionFrame_AtMostTheEntry`. Task 82 measures every
  function again, Tasks 59, 60 and the batched ones included.
### Task 48: Test the pressure module on whole liquid scenes
- [ ] **Kind:** integration. **Review:** Opus: (1) is each expectation the design's with its bound? (2) why does the
  known-open test fail? **Needs:** 25, 30, 44. **Touches:** `tests/pressure/pressure_scenes_one_piece.test.cc`,
  `docs/known-open-physics.md` (new). **Brief:** Chain `FindLiquidSurface` (Task 22 fields) -> `FindAirPockets` ->
  `BuildPressureEquations` -> `SolvePressure`, box and two-level grids, 1000, 9.81, dt 0.01. Functional: rows
  "Hydrostatic column" (open top 0.4 x 0.4, w 0.1, two-level big 0.2 below z 0.4, H 0.43 or 0.53, Z pieces at `-g
  dt`), `SolvePressure, WritesStepArrays`, "Driven solid, swept volume" (domain box 0.8 x 0.4, w 0.1, H 0.27, plane x
  0.05 at +0.1 m/s), "Static drop" (R 8 w, 16 w, w 1 mm, sigma 0.0728, dt 5e-4; at 16 w about 46,000 cells, one
  solve). Known-open `DrivenSolidReceivingVolume_KnownOpen` (outflow `U * 0.27 * 0.4`) and its line in
  `docs/known-open-physics.md` (created here, one-line header).
### Task 49: Test sealed and open blobs together
- [ ] **Kind:** integration. **Review:** Opus: (1) is the chamber's mean the carried mean? **Needs:** 48. **Touches:**
  `tests/pressure/pressure_scenes_blobs.test.cc`. **Brief:** Functional: rows "Sealed container moved as one" (full box
  4^3 of 0.1 m, sides at (0.1, 0, 0): `incompatible_volume_rate` within 1e-12 of `sum |solid_volume_rate|`, X pieces
  0.1) and "Two blobs, one sealed" (`BuildBoxGrid` 8 x 4 x 4 of 0.1 m, a solid wall at x 0.4; open water to H 0.3 in x <
  0.4, a full chamber in x > 0.4 at 500 Pa; mirrored in x: same pressure by position, 1e-9).
### Task 50: Test gas beside liquid and two liquids at rest
- [ ] **Kind:** integration. **Review:** Opus: (1) does the gas path read the committed array only? **Needs:** 28, 48.
  **Touches:** `tests/pressure/pressure_scenes_gas_and_two_liquids.test.cc`. **Brief:** Functional, hydrostatic column
  unless stated: rows `CellContent::kGas, SameAsLiquid`, "Gas pressure at the liquid surface" (200 Pa),
  `RisingGasPressureFollowedEachSolve` (100, 150, 225 Pa), "Two liquids at rest" (oil 800 over water 1000, boundary z
  0.2375, Task 28's two grids, public path `ComputeDistanceToSurface` (all, then each material) to `SolvePressure`).
### Task 51: Test two liquids that do not mix over many steps
- [ ] **Kind:** integration. **Review:** Opus: (1) fields rebuilt from the moved boundary each step? **Needs:** 50.
  **Touches:** `tests/pressure/two_liquids_over_steps.test.cc`. **Brief:** Closed box 0.4 x 0.4 x 0.8, w 0.05 (1,024
  cells), oil 800 over water 1000, g 9.81, `mixture_density` by hand; each step `before = previous after - g dt` on Z
  pieces, boundary moved by dt x mean vertical velocity of its crossed pieces, fields rebuilt. Functional, dt 0.005:
  `FlatLayersAtRest_HydrostaticWithJump` (`p_low - p_high = g (1000 * 0.0125 + 800 * 0.0375)`),
  `LighterLayerStaysFlatForHundredSteps` (`1e-3 w`; `max|u| <= 2e-5 w`), `BumpUnderLighterLayer_DoesNotGrow` (`0.2375 +
  0.1 w cos(2 pi x / 0.4)`, 100 steps: <= `1.05 * 0.1 w`), `BumpUnderHeavierLayer_Grows` (swapped: > `0.1 w`),
  `OilDropNoGravity_JumpIsTwoSigmaOverRadius` (0.03, Task 28's drops, one solve, 2 %). Rejects: the jump reversed.
### Task 52: Check repeat runs and list the GPU scene runs
- [ ] **Kind:** device. **Review:** Opus: (1) does every `gpu` scene write its digest? **Needs:** 29, 31, 45, 49, 51.
  **Touches:** `tests/pressure/pressure_scenes_repeat.test.cc`, `tests/pressure/pressure_scenes_on_gpu.test.cc`.
  **Brief:** Functional `cpu`: row "Repeat run" `RepeatRun_SameFields` (Tasks 48 to 51 twice). `gpu`: `OnGpu_MatchesCpu`
  (every scene, the two-liquid ones included), `OnGpuRepeatRun_SameFields`, `TwoMillionEquations_Converges` (128^3
  sealed box, 2,097,152 equations, one driven side matched by an added rate; prints iterations and ms per iteration).
### Task 53: Add the formulas of blocking materials and sealed gas
- [ ] **Kind:** numerics. **Review:** Opus: (1) recompute the three hand values. **Needs:** 3, 12, 15. **Touches:**
  `cell_equation_math.h`, `cell_equation_math.test.cc`, `pressure_memory_estimate.cc`,
  `pressure_memory_estimate.test.cc`, `pressure_buffers_cpu.cc`. **Brief:** Design 3 `cell_equation_math.h` (A18), C2.
  Entries: material faces (`sizeof(BlockingMaterialFace) + 16 + 2 x 12 + 16` each), sealed gas blobs
  (`sizeof(SealedGasBlob) + 24`), blob of connection (4 per face place); the order buffers' count the larger of
  `max_face_pieces` and `max_blocking_material_faces`. Unit: rows `ComputeMaterialFaceCoefficients, MatchDefinition`
  (1.6666667e-6, 6.6666667e-4), `ComputeGasSqueezeAllowance, MatchesDefinition` (2.6436e-6),
  `ComputeMaterialVelocityAfterPressure, PushesFromHighToLow` (0.666667); `ComputeBufferBytes, CouplingEntries` (10
  blocks, 100 faces, 4 blobs), `CouplingSizesZero_SameBytes`. Rejects: `flow_per_pressure = dt A / m`.
### Task 54: Put the inertia of blocking materials in the pressure equations
- [ ] **Kind:** numerics. **Review:** Opus: (1) trace a one-ended face through own weight and right side. **Needs:** 39,
  42, 53. **Touches:** `pressure_equations_{cpu.cc,steps.h}`, `pressure_ladder_{cpu.cc,steps.h}`,
  `solve_pieces_{cpu.cc,steps.h}`, `flow_imbalance.h`, `coupled_solve_pieces.h`,
  `pressure_equations.material_faces.test.cc`, `pressure_ladder.material_faces.test.cc`, `coupled_solve_pieces.test.cc`.
  **Brief:** Design C2 (a), (d), (e), A24 piece comments; port `mixed_contact_3d.cc:432-534`,
  `plastic_solid_boundary_3d.cc:406-546` (lumped). Unit: rows `MaterialFaceBetweenTwoCells_WeighsLikeAConnection` (two
  cells of 0.1 m, shared piece blocked, A 0.01, m 0.5, dt 0.01: `g = 2e-6`, 1e-15),
  `MaterialFaceOneSolvedEnd_IsAReferenceEnd` (a lid of 16), `MaterialFaceAtCoverageVelocity_SameFlowAsWithout` (1e-14),
  `MaterialFaceErrors_AreBadInput`, `MaterialFacesInRungZero`, ladder `SymmetricAndPositiveWithMaterialFaces`,
  `MaterialFacesAccepted_MatchHandValues` (+2e-6 whatever the scale; `kLeftOut` p (1, 0): -2e-6, +2e-6). Rejects: `g_k`
  times `connection_scale`.
### Task 55: Solve sealed gas blobs with the liquid pressure
- [ ] **Kind:** numerics. **Review:** Opus: (1) trace one blob's elimination into a cell's operator and right side.
  **Needs:** 54. **Touches:** `pressure_equations_{cpu.cc,steps.h}`, `pressure_ladder_cpu.cc`, `solve_pieces_cpu.cc`,
  `pressure_equations.sealed_gas.test.cc`, `coupled_solve_pieces.test.cc`,
  `tests/pressure/equations_symmetric_and_positive.test.cc`. **Brief:** Design C2 (b) to (e). Unit: Review Focus 4
  `AirEndPrecedence_SealedBlobFirst` (gas 300 Pa in the blob: `sigma curvature + 7` Pa), design rows
  `LiquidUnderSealedBlob_IsCanBeSqueezed`, `TwoBodiesOfWaterUnderOneBlob_AreOneLiquidBlob`,
  `SealedBlobErrors_AreBadInput`, `SealedBlobConnectionsAreReferenceEnds`, `BlobFormsWithoutBlobBuffer_IsBadInput`;
  functional: row `SealedBlobElimination_EqualsSchurProduct` (column 2 x 2 x 6 of 0.05 m, four gas cells, 20 random x,
  1e-13), rows `SymmetricAndPositiveWithMaterialFaces`, `...WithSealedBlob` (the mixed-size scene plus two two-ended
  faces, four one-ended, then the blob, then both; 1e-12). Rejects: the blob's `g_c` counted twice.
### Task 56: Correct material faces and sealed gas in the pressure solve
- [ ] **Kind:** numerics. **Review:** Opus: (1) recompute 3333.33 Pa and 2/3 m/s; (2) are the outputs written only after
  the check? **Needs:** 44, 55. **Touches:** `pressure_solve_{cpu.cc,steps.h}`, `solve_pieces_cpu.cc`,
  `flow_imbalance.h`, `pressure_solve.coupled.test.cc`. **Brief:** Design 3 A18 parts of `SolvedArrays`,
  `FlowImbalanceReport`, `CheckFlowImbalance`; C2; step 19 (`G_j`, `h_j`, `dq -= sum G_j h_j`). Unit: design rows
  `LiquidCellUnderMaterialFace_ShareMomentum` (0.1 m, 1000, low Z to air open 0.01, distance 0.1, u 1; lid A 0.01, m
  0.5, u* 0; dt 0.01; M 1 kg: 3333.33 Pa, 2/3 m/s, 1e-9), `LiquidCellUnderSealedGas_SpringStep` (width 1, rho 1, dt 1,
  area 1, distance 0.5, u 1; V 1.4, p0 1 (S 1): 0.25, 0.5, 0.5 m/s), `MaterialFlowFromPressure` (p 3000),
  `SealedBlobRowChecked` (p 0.3), `CouplingAbsent_SameFieldsAsBefore`, `CouplingSpansWrongSize_IsBadInput`. Rejects:
  material velocity from solver vectors.
### Task 57: Let the pieces carry sealed gas pressures
- [ ] **Kind:** numerics. **Review:** Opus: (1) recompute each hand value of the spring fixture. **Needs:** 56.
  **Touches:** `coupled_solve_pieces.h`, `flow_imbalance.h`, `solve_pieces_{cpu.cc,steps.h}`,
  `coupled_solve_pieces.sealed_gas.test.cc`. **Brief:** Design 3 the blob-buffer forms and
  `ComputeBlockingMaterialVelocities`. Task 56's spring fixture (`g = 2`, velocity per pressure 2, inertia 0.5, S 1, c
  0). Unit: rows `SealedGasRowFromGivenPressure` (q 0.5: 0; 0.6: -0.1), `SealedGasFarEndFromGivenPressure` (-0.25 N s;
  0.5 m/s), `SealedGasOwnWeight` (2; null 3), `SealedGasStartIsCarried` (0.3), `ComputeBlockingMaterialVelocities,
  MatchesFormula` (0.6 m/s; wrong size `kBadInput`), `GivenBlobPressureChecked` (1e-5 1/s; q 0.6 `kNotConverged`; size 0
  `kBadInput`). Rejects: the far end without `ref_c` under `kIncluded`.
### Task 58: Let the pieces take given material and solid velocities
- [ ] **Kind:** numerics. **Review:** Opus: (1) is the free-solid sign the one giving `+dt push^T G push`?
  **Needs:** 57. **Touches:** `coupled_solve_pieces.h`, `pressure_equations.h`, `pressure_equations_cpu.cc`,
  `solve_pieces_{cpu.cc,steps.h}`, `coupled_solve_pieces.coupled_velocities.test.cc`. **Brief:** Design 3
  `CoupledVelocities`, its forms, `ComputeCoupledPush`, the `material_face_scale` form,
  `free_solid_motion_before_pressure`; a per-cell helper picks a given `w_k` or Task 54's elimination. Unit: rows
  `GivenMaterialVelocity` (w 0.3: -0.003, +0.003), `GivenFreeSolidMotion` (the mixed-size scene's solid, seeded xi),
  `MaterialAndFreeSolid` (1e-4, -1e-4, 0.3 N s), `MaterialFaceScale` (1e-6; null 2e-6), `CoupledVelocitiesChecked`
  (6.6667e-4; `w + 1e-3` `kNotConverged`), `ShortBuffers_AreBadInput`. Rejects: `g` added to given `w`.
### Task 59: Solve blocking materials and sealed gas on the GPU
- [ ] **Kind:** device. **Review:** Opus: (1) are blob sums per-group with one thread per cell gathering? **Needs:**
  45, 56. **Touches:** `pressure_equations_gpu.{h,cu}`, `pressure_ladder_gpu.cu`, `pressure_solve_gpu.{h,cu}`,
  `tests/pressure/coupled_solve_steps_in_every_thread_order.test.cc`, `tests/pressure/coupled_solve_on_gpu.test.cc`.
  **Brief:** Lists by `BuildGroupsByDestination`; every-thread replay and `gpu` on Tasks 54 to 56 scenes (equations,
  ladder, solve; solve bounds; twice `_SameFields`); `no_gpu` `CoupledOnGpuWithoutAGpu_IsRunOnCallFailed`.
### Task 60: Run the coupled pressure pieces on the GPU
- [ ] **Kind:** device. **Review:** Opus: (1) is each free solid's push sum per-group with no atomics? **Needs:** 58,
  59. **Touches:** `solve_pieces_gpu.{h,cu}`, `tests/pressure/coupled_pieces_steps_in_every_thread_order.test.cc`,
  `tests/pressure/coupled_pieces_on_gpu.test.cc`. **Brief:** Material and free-solid buffers whole on the GPU. `gpu`:
  rows `CoupledSolvePieces, OnGpu_EqualsCpu` (Task 55's column with Task 54's faces) and `CoupledVelocityPieces,
  OnGpu_EqualsCpu` (Task 58's values).
### Task 61: Test liquid resting on and floating a light material
- [ ] **Kind:** integration. **Review:** Opus: (1) recompute `x*` and `omega`; (2) does the lagged reference grow as
  stated? **Needs:** 56. **Touches:** `testing/pressure_scenes.{h,cc}`, `tests/pressure/snow_layer_scenes.test.cc`.
  **Brief:** Design "Coupling scene tests" rows with their setups; Ruling 22: the test computes `x* = -(A p_1 + m_s g) /
  k` (= -9.8100e-3 m) from the setup, never from a written value, and starts there. Scenes gain
  `BuildBlockingMaterialFacesForTest(grid, snapshot, face_mass, velocity)`. Functional:
  `WaterOnSnowLayer_InterfaceHoldsAndCarriesTheWeight` (4 x 4 x 8 of 0.05, 500 steps),
  `LightSnowLayer_StableWhereLagGrows`, `FloatingSnowLayer_FloatsAtDisplacedDepth` (16 x 2 x 12 of 0.025, 300 steps),
  `FloatingSnowLayer_OscillationDoesNotGrowWhereLagGrows` (500 steps); lagged references test-only. At most 384 cells.
### Task 62: Test a sealed gas pocket solved with the liquid
- [ ] **Kind:** integration. **Review:** Opus: (1) recompute `k`, `omega` and `1 / sqrt(1.01)`. **Needs:** 56.
  **Touches:** `tests/pressure/sealed_gas_scenes.test.cc`. **Brief:** Design rows with setups:
  `SealedGasAboveColumn_PeriodIsSpringPeriod` (3,142 steps of 64 cells), `SealedGasAboveColumn_StableWhereLagGrows` (79
  steps), `SealedGasHeatedAboveStillWater_RisesInTheSameSolve` (6.5625 Pa). Between steps the loop does gas's part only:
  `V -= dt` inflow, `p0 = atmosphere + sealed_gas_pressure`, carried.
### Task 63: Check the pressure solve against an exact reference
- [ ] **Kind:** numerics. **Review:** Opus: (1) is the reference independent of the C++ (dense, exact, the blob a true
  unknown)? **Needs:** 56. **Touches:** `reference/pressure/dense_cell_equations{,_test}.py`,
  `tests/pressure/data/dense_cell_equations_cases.txt`, `tests/pressure/dense_reference.test.cc`. **Brief:** Design 7
  "Python reference" (Ruling 3). Standard library; doubles read as `fractions.Fraction`; exact elimination; the step 16
  mean after; rounded once. Four cases of tens of cells, each with a size step, partly filled cells, a jump, squeeze
  allowance, a driven solid and a sealed blob; the fourth also two two-ended and three one-ended material faces and a
  sealed gas blob on four cells (an extra unknown). One line per case, `float.hex`, read through
  `FLUIDITY_DENSE_CELL_EQUATIONS_CASES_PATH`. Tests: Python `test_cases_file_is_current`,
  `test_solution_satisfies_every_equation`; functional row `DenseReference, FourCases_MatchStoredAnswers` (1e-8).
  Rejects: a sealed blob by least norm without the mean rule.
### Task 64: Prove the pressure equations have only blob constants as free values
- [ ] **Kind:** numerics. **Review:** Opus: (1) do the theorems state design 7's three claims with material faces in the
  model? **Needs:** 34. **Touches:** `proofs/Fluidity/PressureEquations.lean`, `proofs/Fluidity.lean`. **Brief:** From
  `main:proofs/Fluidity/Pressure.lean`, `PressureTopology.lean`: `pressure_equations_positive_semidefinite`,
  `pressure_equations_null_space_is_blob_constants`, `pressure_equations_solvable_iff_blob_sums_vanish`; weighted pairs
  and single ends; no pin theorem; the sealed gas elimination not proved. No `sorry`; the gate's `proof` step.
### Task 65: Compare pressure formulas with the values main's tests expect
- [ ] **Kind:** mechanical. **Review:** none (comparison only). **Needs:** 10, 25, 56. **Touches:**
  `testing/pressure_main_comparison_cases.h`, `tests/pressure/pressure_main_comparison.test.cc`. **Brief:** Design 7
  "Against the proof of concept"; Ruling 16. Values `main`'s own tests state (`git show main:native/tests/...`),
  rotated; the header says where each is written and lists each case with none, with the hand fixture or exact case
  covering it (the open-sea wave among them). Functional: `MainComparison,
  CoefficientsAndSolves_MatchTheValuesMainExpects` (1e-12; solves at twice the old limit),
  `PlanarSnowTrial_EqualsOneMaterialFace` if `main`'s snow test states numbers. No case left: BLOCKED, with the list.
### Task 66: State which blocks a solve batch loads
- [ ] **Kind:** definition. **Review:** Opus: (1) is the reference independent of `FindBorderBlocks`? (2) is it complete
  (bigger blocks, two stacked widths)? **Needs:** 3, 16. **Touches:** `testing/batch_cut_reference.{h,cc}`,
  `testing/batch_cut_reference.test.cc`, `tests/pressure/batch_cut_on_random_grids.test.cc`. **Brief:** Design 3
  `ApplySolveBatches`, 6 "Block ranges". Reference: a range's touching border is every block holding a cell whose
  `grid::GeometricGrid` box shares a point with a range cell's box, plus every bigger block, up to level 0, of each
  block of the set and of each block read; a stacked width applies it again; the largest `n` by a linear scan of
  `grid::BuildRanges`. Functional on the first 100 of `BuildShuffledRandomGrids()`, max loaded `3 *
  CountBlocksInLargestLayer`, widths `{kTouchingCells}` and two of them: the checker names "same size level only" and
  "one layer for two widths". Task 69 makes the cut pass it.
### Task 67: State how labels join across solve batches
- [ ] **Kind:** definition. **Review:** Opus: (1) is the reference one union-find over the whole grid? **Needs:** 66.
  **Touches:** `testing/label_join_reference.{h,cc}`, `testing/label_join_reference.test.cc`. **Brief:** Design 3
  `JoinLabelsAcrossBatches`, 5 F. Reference: whole-grid labels by union-find (smallest cell place of each set); a
  per-batch labeller over a loaded piece and the joins of every border cell. Unit, hand: a chain through five batches,
  two bubbles one across a range edge, a set reached only through a stacked border cell; the checker names "joins from
  range cells only". Task 73 makes the join pass it.
### Task 68: State when the whole liquid geometry is valid
- [ ] **Kind:** definition. **Review:** Opus: (1) is the reference the readers' (equal to a one-piece run of that try)?
  **Needs:** 3, 24. **Touches:** `testing/snapshot_mark_reference.{h,cc}`, `testing/snapshot_mark_reference.test.cc`.
  **Brief:** Ruling 13, design 3 `WriteSnapshotRange`. Reference: the whole buffers hold try `t` exactly when every
  pass-1 array equals, by field words, a whole-grid `FindLiquidSurface` of try `t`. Unit, `BuildTwoLevelGrid` of 4 block
  layers, 2 tries, other particles, 2 ranges, a `kCellSplitBySolid` in each range in turn: the expected mark per case;
  the checker names "mark on the first success". Task 72 passes it.
### Task 69: Cut a grid into batches for a solve that does not fit
- [ ] **Kind:** integration. **Review:** Opus: (1) do entries equal handed-out bytes? (2) is the cut the largest `n`?
  **Needs:** 15, 66. **Touches:** `solve_batches.h`, `solve_batches_cpu.cc`, `solve_batches.test.cc`,
  `tests/pressure/batch_cut_on_random_grids.test.cc`. **Brief:** Design 3 `SolveBatches`, `BuildSolveBatches`,
  `BuildSolveBatchesMemoryEstimate`, `ApplySolveBatches`. Plan decisions: owns `OrderBuffers` (`max_loaded_blocks`) and
  the `GridBuilderBuffers` lent to the loaded `GridBuffers`; entries `pressure: solve batches <what>`: loaded grid
  (`BuildGridMemoryEstimate(run_on, 1, max_loaded_blocks)`), border search, two border buffers and the map copy (4 B per
  block), border lists (`kCpu`, 8 B per block), staging (`kCpu`, `max_loaded_blocks * 240 * 64`), order buffers. Unit:
  rows `OneLayerDoesNotFit_IsRunOnCallFailed`, `MatchesAllocatedBytes`, `IntoRunMemory_HandsOutExactlyTheEstimate` (64
  blocks, loaded 16); functional rows `RangesCoverEveryBlockOnceAndFit`, `LargestRangeIsChosen` (Task 66's check).
  Rejects: one layer for two widths.
### Task 70: Load solve batches and copy their values
- [ ] **Kind:** integration. **Review:** Opus: (1) is the range written back as one slice? (2) are copies counted by
  direction? **Needs:** 69. **Touches:** `solve_batches.h`, `solve_batches_{cpu.cc,steps.h}`,
  `solve_batches.copies.test.cc`. **Brief:** Design 3 `LoadSolveBatch`, the four copy templates, `SolveCopyReport` and
  its two functions, the details paragraph (instantiations, `sizeof <= 64`). Unit, `BuildTallBoxGrid(RunOn::kCpu, 0.1,
  {8, 8, 64})`: design rows `LoadedBlocksEqualWholeBlocksThroughTheMap`, `WritesRangeBlocksOnly`,
  `ItemsOfLoadedBlocksInPieceOrder` (0 to 5 items), `WholeTooShort_IsBadInput`, `CancelSet_IsCancelledAndLoadsNothing`,
  `CountsLoadsSweepsAndBytes` (two sweeps of 4 batches: 8 loads). Rejects: border blocks written back.
### Task 71: Keep the pressure working buffers in CPU memory for batches
- [ ] **Kind:** integration. **Review:** Opus: (1) is each entry's `where` the design's? **Needs:** 53, 70. **Touches:**
  `pressure_buffers.h`, `pressure_buffers_cpu.cc`, `pressure_memory_estimate.cc`, `pressure_buffers_access.h`,
  `pressure_buffers.test.cc`, `pressure_memory_estimate.test.cc`. **Brief:** Design 3 `max_loaded_blocks`,
  `FindSolveBatches`, `ReadSolveCopyReport`, `ResetSolveCopyReport(PressureBuffers&)`, the batched estimate; 5 F. Pass-1
  arrays, rungs 1+, factors (`4 max_cells`) and per-block or given entries `kRunOn`; other per-place entries `kCpu`
  (`kLockedForCopies`) and again `kRunOn` at `max_loaded_blocks`; order buffers the largest of `max_loaded_blocks *
  240`, `max_cells`, `max_blocking_material_faces`. Unit: row `BatchedLayout_EntriesSplitByWhere` (64, loaded 16), the
  batched case of `IntoRunMemory_...` (loaded 4), `LoadedBlocksAboveMaxBlocks_IsBadInput`,
  `BatchedBuffers_ReportZeroAfterReset`, `OnePieceBuffers_DoesNothing`.
### Task 72: Copy a range's liquid geometry into the whole buffers
- [ ] **Kind:** numerics. **Review:** Opus: (1) is the whole mark 0 first and the piece's on success (Ruling 13)? (2)
  are the scalars the largest? **Needs:** 68, 71. **Touches:** `pressure_buffers.h`, `snapshot_range_cpu.cc`,
  `pressure_buffers.snapshot_range.test.cc`, `tests/pressure/snapshot_range_pieces.test.cc`. **Brief:** Design 3
  `WriteSnapshotRange`; A30 assertion. Unit: `PieceOfAnotherGrid_IsWrongGridVersion`, `PieceMarkZero_IsWrongStageOrder`;
  functional row `PiecesGiveTheWholeGrid_SameFields` (`BuildTwoLevelGrid` 8 layers, analytic surface, slanted solid,
  ranges of 2 layers) and Task 68's cases. Rejects: the first range's mark kept after a later range fails.
### Task 73: Join labels across solve batches
- [ ] **Kind:** numerics. **Review:** Opus: (1) does the smallest label win through any chain? **Needs:** 67, 70.
  **Touches:** `solve_batches.h`, `label_join_cpu.cc`, `solve_batches.label_join.test.cc`. **Brief:** Design 3
  `LabelJoin`, `JoinLabelsAcrossBatches`. Unit: rows `ChainThroughFiveBatches_SmallestLabelWins`,
  `NoJoins_EveryLabelItsOwn`; Task 67's cases. Rejects: one pass of joins in list order.
### Task 74: Find air pockets and material boundaries in batches
- [ ] **Kind:** numerics. **Review:** Opus: (1) pocket volumes per-group? (2) the list written once? **Needs:** 28, 30,
  72, 73. **Touches:** `air_pockets_cpu.cc`, `material_boundary_cpu.cc`,
  `tests/pressure/pockets_and_boundaries_in_batches.test.cc`. **Brief:** Design 5 F. Functional, one piece and loaded 3
  and 5 times `CountBlocksInLargestLayer`: rows `FindAirPockets, InBatches_...` (domain box 0.8 x 0.8 x 1.6, w 0.05, two
  bubbles, one across a boundary, a vented column), `FindMaterialBoundaries, InBatches_SameEntries` (Task 28's uniform
  drop grid; the drop, in block layers 2 to 5, crossed by a cut of each load). Rejects: labels not joined.
### Task 75: Build the pressure equations in batches
- [ ] **Kind:** numerics. **Review:** Opus: (1) are indexes a prefix sum? (2) are 64 bisections 64 sweeps? **Needs:**
  36, 55, 74. **Touches:** `pressure_equations_cpu.cc`, `volume_correction_cpu.cc`, `pressure_buffers_access.h`,
  `tests/pressure/equations_in_batches.test.cc`. **Brief:** Design 5 F. Functional: rows `BuildPressureEquations,
  InBatches_...` (the mixed-size scene `({4, 4, 32}, 1)`; Task 54's faces; `max_loaded_blocks` 7 and 10 (one big block
  needs 6 border blocks): at 7 `batches.range(b)` holds the liquid blob in 3+ batches, the slanted solid's crossed cells
  in 2+, else BLOCKED with the batch map), `ComputeVolumeCorrectionRate, InBatches_...` (four batches),
  `BuildPressureEquations, CancelBetweenBatches_IsCancelled` (a hook at load 3). Rejects: indexes counted per batch.
### Task 76: Build and apply the pressure ladder in batches
- [ ] **Kind:** numerics. **Review:** Opus: (1) is rung 1 independent of the cut? **Needs:** 42, 75. **Touches:**
  `pressure_ladder_{cpu.cc,steps.h}`, `tests/pressure/ladder_in_batches.test.cc`. **Brief:** Design 5 F, 18; alone the
  pass takes 4 sweeps. Functional on `BuildTallBoxGrid(RunOn::kCpu, 0.1, {4, 4, 32})` (8 block layers, 512 cells),
  loaded 3 and 5 times `CountBlocksInLargestLayer`: rows `InBatches_SameRungsAsOnePiece` (two blobs),
  `InBatches_SameOutputAsOnePiece` (a sealed blob filling z 0 to 1.2 under a solid lid, three block layers; the batched
  room and a drop beyond it, 1e-12), `InBatches_SymmetricAndPositive`. Rejects: rung 1 numbered per batch.
### Task 77: Solve for the pressure in batches
- [ ] **Kind:** numerics. **Review:** Opus: (1) are sweeps A to D the one-piece arithmetic? (2) is nothing written
  before acceptance? **Needs:** 56, 76. **Touches:** `pressure_solve_{cpu.cc,steps.h}`,
  `testing/pressure_scenes.{h,cc}`, `tests/pressure/pressure_solve_in_batches.test.cc`. **Brief:** Design 5 F; the six
  steps of `<proc-solve-pressure-in-batches>`. Scenes gain `CompareBatchedWithOnePiece`: a scene solved in one piece and
  with `max_loaded_blocks` 3, 5 and 7 times `CountBlocksInLargestLayer`, checked against design 6's batched tolerances,
  the three cuts `_SameFields`. Functional: rows `TwoCellFixturesInATallGrid_SameAsOnePiece` (Task 39's hand geometry,
  rates and reference on two neighbouring cells of `BuildTallBoxGrid(RunOn::kCpu, 1, {4, 4, 32})`, the rest `kSolid`),
  `CancelBetweenBatches_ReturnsCancelledOutputsUntouched` (7th load), `FailureInOneBatch_PublishesNothing` (NaN in the
  last batch: `kNotFinite`, that cell), `SweepsPerIteration` (3; 4 with a sealed blob). Rejects: outputs per batch.
### Task 78: Run the pressure pieces and the coupled scenes in batches
- [ ] **Kind:** numerics. **Review:** Opus: (1) is each entry written by exactly one batch? **Needs:** 58, 61, 62, 77.
  **Touches:** `solve_pieces_{cpu.cc,steps.h}`, `tests/pressure/pieces_in_batches.test.cc`,
  `tests/pressure/coupled_scenes_in_batches.test.cc`. **Brief:** Each piece one sweep; blob, material and free-solid
  buffers whole. Functional: rows `CheckFlowImbalance, InBatches_SameReportAsOnePiece`, `CoupledSolvePieces,
  InBatches_SameAsOnePiece`, `CoupledVelocityPieces, InBatches_SameAsOnePiece` (`BuildTallBoxGrid(RunOn::kCpu, 1, {4, 4,
  32})`, the solid in 3 batches); by `CompareBatchedWithOnePiece`, rows `SolvePressureInBatches, WaterOnSnowLayer_...`
  (16 x 16 x 32 at w 0.0125, one step) and `SealedGasAcrossBatches_...` (Task 62's heated pocket at w 0.0125, the blob
  over four layers, 6.5625 Pa, 1e-9). Rejects: a border entry written by the neighbouring batch too.
### Task 79: Copy solve batches on the GPU
- [ ] **Kind:** device. **Review:** Opus: (1) does only the staging slice cross? **Needs:** 60, 78. **Touches:**
  `solve_batches_{cpu.cc,steps.h}`, device files of `solve_batches`. **Brief:** `GatherBlocksIntoPiece` and one block's
  group partial. Device files on `BuildTallBoxGrid(run_on, 0.1, {8, 8, 64})`; `gpu`: `ApplySolveBatches,
  OnGpu_SameCutAsCpu`, `WriteBatchValues, OnGpu_LoadedEqualsWholeThroughTheMap`.
### Task 80: Build the pressure equations in batches on the GPU
- [ ] **Kind:** device. **Review:** Opus: (1) is the batched GPU build `_SameFields` as one piece? **Needs:** 29, 75,
  79. **Touches:** `{pressure_equations,air_pockets,volume_correction,material_boundary}_gpu.cu`,
  `tests/pressure/equations_in_batches_on_gpu.test.cc`. **Brief:** `gpu`: `BuildPressureEquations,
  InBatchesOnGpu_SameFieldsAsOnePieceOnGpu`, `FindAirPockets, InBatchesOnGpu_SameFields` (Tasks 74, 75),
  `FindMaterialBoundaries, InBatchesOnGpu_SameEntries` (Task 74's drop).
### Task 81: Test batched pressure solves against one piece
- [ ] **Kind:** integration. **Review:** Opus: (1) are the three cuts `_SameFields`? (2) is each analytic expectation
  kept? **Needs:** 78. **Touches:** `tests/pressure/batched_scenes.test.cc`. **Brief:** Design "Batched against one
  piece" rows: 8 block layers or more, by `CompareBatchedWithOnePiece`. Functional: `HydrostaticColumn_...` (0.4 x 0.4 x
  1.6, w 0.025, H 1.43), Review Focus 5 (32^3 at w 0.0625, 1e5 Pa), `TwoBlobsOneSealed_...`,
  `FreeSolidAcrossBatches_...`, `FitsOnlyInBatches` (half the one-piece `kRunOn` bytes), `RepeatRun_SameFields`. Largest
  32,768 cells x 4 runs: under 60 s.
### Task 82: Solve for the pressure in batches on the GPU
- [ ] **Kind:** device. **Review:** Opus: (1) does the 128^3 box keep the one-piece iteration count? (2) is the stack
  entry raised to every function's frame? **Needs:** 47, 80, 81. **Touches:** `pressure_ladder_gpu.cu`,
  `pressure_solve_gpu.cu`, `solve_pieces_gpu.cu`, `pressure_memory_estimate.cc`, `pressure_solve.no_gpu.test.cc`,
  `tests/pressure/pressure_solve_in_batches_on_gpu.test.cc`. **Brief:** `gpu`: `SolvePressureInBatches,
  OnGpu_WithinToleranceOfOnePieceOnGpu` (Task 81's scenes and Task 78's two coupled rows), `OnGpuTwice_SameFields`,
  `OnGpuTwoCuts_SameFields`, `TwoMillionEquationsInBatches_Converges` (128^3, loaded a quarter: prints seconds and bytes
  per iteration); `no_gpu` `BatchedLayoutOnGpuWithoutAGpu_IsRunOnCallFailed`. The stack entry of Task 47 becomes the
  largest frame of every pressure GPU function, Tasks 59, 60, 79, 80 and this one included.
### Task 83: Record pressure as compiled for the GPU and not run
- [ ] **Kind:** mechanical. **Review:** Sonnet, scoped to: the reread files, `docs/gpu-runs.md`, the as-built list.
  **Needs:** all. **Touches:** those files, `docs/gpu-runs.md`, `tools/check_rules_allowed_names.txt` (if asked).
  **Brief:** Reread each file three or more tasks change (`pressure_equations_cpu.cc`, `solve_pieces_cpu.cc`,
  `pressure_solve_cpu.cc`, `pressure_ladder_cpu.cc`, `liquid_surface_cpu.cc`, `pressure_buffers.h`,
  `pressure_memory_estimate.cc`) as a C++ programmer new to fluids; comments only, each fix a new commit. Report each
  design section delivered differently (every "Plan decision"). `docs/gpu-runs.md`: pressure "compiled, not run", its
  `gpu` and `no_gpu` programs, what to look for. Full gate, push `rebuild`, read CI once.

## For later modules (not tasks of this plan)

- **Guided free solids (A59, Ruling 9):** `AllowedMotions` in `FreeSolidInertia`, the guided `ComputeGuidedInverseMass`,
  `ComputeGuidedSolidMotion`, the `column_count > 0` blob join, design rows `HingeColumn_...`, `GuidedFreeSolid_...`,
  `TiltedRailInLiquid_...`, `HingedBodyInLiquid_...`, `AxisAlignedGuides_...`: a group run with the solids module after
  its `solids/guide_math.h` task.
- **Loading `was_solved` and `cell_was_solved` into a grid piece (Ruling 17):** the step's or the batches' plan.
- **Deep liquid without particles (A64):** `is_grid_only_region` and its two tests: the cell resize plan's later group
  of that name.
- **Open for the owner** (design 11): the material's own stiffness in the solve; the sealed gas elimination unproved;
  `solve_piece_share` and the room `4 max_cells`; streaming the geometry.

## Coverage: every section 7 row of design 05 and its task

| Tasks, in order | Design 7 rows, one group per task, groups split by `;` |
|---|---|
| 5; 6; 9; 10; 12; 14; 15; 17; 18; 21; 24; 26; 30 | `ToName`, `ToPressureFailure`; `ComputeBlockedCornerAreas, SumsToBlockedArea`; "Step limit"; "Pressure law" (round trips), "Air pocket law"; `ComputeGuidedInverseMass, SixAxisColumns_IsInverseMass`; `BuildPressureMemoryEstimate, OnGpuEntries_CountedWithoutAGpu`; `IntoRunMemory_HandsOutExactlyTheEstimate` (one piece), `RunMemoryOneByteShort_...`; "Open sea" dispersion; "Open sea" relaxation; `ParticlesSizedToTheirCell_NoAirInsideCoarseCells`; "Clipping, flat surface", `ComputeDistanceToSurface, AllZeroMask_IsNoLiquid`; "Cell eighths and centres"; "Air pocket classes" |
| 32; 33; 34; 38; 39; 41; 42; 44; 46 | `ComputeEquationIndexes, MatchesBuild`; "Equations are symmetric and positive", "Pressure law" (incompressible build); "Sealed blob, one side pushed in", "Errors", `ComputeBlobOfCell`, `SealedBlobCheck, WhenRatesApplied`; `ComputeFlowImbalance, OneFaceInflow_IsPositive`; "Check is independent"; "Ladder", `FirstRungMembersShareOneBlock`, `BlobOfTwentyEquations_...`, `DirectSolveRoomFull_...`; "Ladder as preconditioner"; "Two cells", "Linear pressure in a sealed cube", `CancelSet_...`, `FreeSolidRankOne_...`; `FailedCall_LaterReadersAreWrongStageOrder`, `FailedSolve_MarkIsZero` |
| 48; 49; 50; 52; 5, 15, 21, 24, 30, 32 | "Hydrostatic column", "Driven solid, swept volume", "Static drop", `SolvePressure, WritesStepArrays`; "Sealed container moved as one", "Two blobs, one sealed"; `kGas, SameAsLiquid`, gas at the surface, `RisingGasPressure...`, "Two liquids at rest"; "Repeat run", 2 million equations; `<Function>, <ImpossibleState>_IsInternalFault` (one per state) |
| 53; 54; 55; 56; 57; 58; 60 | `ComputeMaterialFaceCoefficients`, `ComputeGasSqueezeAllowance`, `ComputeMaterialVelocityAfterPressure`; `MaterialFaceBetweenTwoCells`, `OneSolvedEnd`, `AtCoverageVelocity`, `MaterialFaceErrors`, ladder `MaterialFacesInRungZero`, `SymmetricAndPositiveWithMaterialFaces`, `MaterialFacesAccepted_...`; `SymmetricAndPositiveWith...` (both), `AirEndPrecedence_SealedBlobFirst`, `SealedBlobElimination_...`, `LiquidUnderSealedBlob_...`, `TwoBodiesOfWater...`, `SealedBlobErrors_...`, ladder blob row, `BlobForms...`; `LiquidCellUnder...` (two), `MaterialFlowFromPressure`, `SealedBlobRowChecked`, `Coupling...` (two); the six A24 rows; the six A26/A27 rows; `CoupledSolvePieces`, `CoupledVelocityPieces`: `OnGpu_EqualsCpu` |
| 61; 62; 63; 64; 65 | Snow and floating layer rows; sealed gas column and heated pocket rows; Python reference; Lean; against the proof of concept |
| 69; 70; 71; 72; 73; 74; 75; 76; 77 | `ApplySolveBatches` (three rows), `BuildSolveBatchesMemoryEstimate, MatchesAllocatedBytes`; `WriteBatchValues`, `ReadBatchValues`, `WriteBatchGroups`, `LoadSolveBatch`, `ReadSolveCopyReport`; `BatchedLayout_EntriesSplitByWhere`, `IntoRunMemory_...` (batched); `WriteSnapshotRange`; `JoinLabelsAcrossBatches`; `InBatches_...` of pockets, boundaries; of equations, volume correction, `CancelBetweenBatches_IsCancelled`; ladder in batches (three); `SolvePressureInBatches` (five) |
| 78; 81; each device task; 79, 80, 82; each; later | `CheckFlowImbalance`, `CoupledSolvePieces`, `CoupledVelocityPieces` `InBatches_...`, batched snow layer and sealed gas rows; the other five batched scene rows; GPU rows; batched on the GPU; shared headers compiled; the five guided rows |
