# Rebuild Pressure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task
> by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `src/fluidity/pressure/`: where the liquid is (`ComputeDistanceToSurface`, `FindLiquidSurface`), the
boundary between two liquids that do not mix, air pockets, the open sea, the cell equations over face pieces, the solve
with its ladder, the pieces viscosity's joint solve and gas reuse, the one stop rule, blocking materials and sealed gas
inside the solve (A18), and the same solve batch by batch (A15), on the CPU and (compiled, not run) on the GPU.

**Architecture:** Namespace `fluidity::pressure`. Each operation has one public header, a private `_cpu.cc` and, where
it runs on the GPU, a `_gpu.cu` declared in a private `_gpu.h`; both halves call the per-item functions of a shared
`<operation>_steps.h` and the shared formula headers of design 6. Every total is block partials, then `math::TreeSum`.
Inputs of later modules (solids' coverage, pushes and material faces; gas arrays and sealed blobs; materials' stiffness;
the step's arrays) are built by hand in this module's tests, each null and set.

**Tech Stack:** `AGENTS.md` "Language" (host C++23, device C++20 subset); Typst, CeTZ; Lean 4; Python standard library.

**Spec:** `docs/superpowers/specs/modules/05-pressure-design.md` ("the design": section 3 the contract, section 7 the
tests) and `docs/superpowers/specs/2026-11-13-production-rebuild-design.md`. Pre-flight:
`2026-11-14-rebuild-05-pressure-preflight.md`; the ledger's Rulings 1 to 20 are design decisions 30 and 31. Revisions
are listed in `2026-11-14-rebuild-05-pressure-revisions.md` beside this file, never in it.

## Global Constraints

- **Authority.** `AGENTS.md` and `docs/glossary.md` on `rebuild` govern names, comments, structure, tests, the gate and
  commits (never the planning checkout's `AGENTS.md`, which is `main`'s); the dispatch template carries the git rules
  and the kept-out words. Design section 3 is the contract: a task implements the declarations it names exactly; what
  this plan adds is a "Plan decision", listed at hand-over. If the design is wrong: stop BLOCKED with a counterexample
  (grid, place, expected, actual); no corrected rule is built before its defining test exists.
- **Every task:** failing tests first, see them fail, implement, see them pass, run the gate, one commit with the
  subject given; new public names in the message; glossary and paper text in the commit of the code that needs them. A
  "row" is a test row of design section 7, with its setup, expected value and tolerance. Every Opus review also answers
  "which plausible wrong implementation do the tests accept?" with a traced example and checks each number a new comment
  states; `Rejects:` names one the tests must reject.
- **Paths.** A `Touches` path is under `src/fluidity/pressure/` unless it starts with `tests/`, `reference/`, `docs/`,
  `proofs/`, `base/` (that is `src/fluidity/base/`) or names a root file. A task adding a file lists it in its folder's
  `CMakeLists.txt`, and a task creating a shared header creates its `.shared.gpu_compile.test.cu` (neither repeated).
  Shared test code is in `testing/`, library `fluidity_pressure_test_support` (Ruling 4) linking
  `fluidity_particles_test_support fluidity_grid_testing fluidity_base_testing`, never transfer's.
- **Tests.** Unit: one call or a short hand list, beside its header (`<header>.test.cc`, `<header>.<topic>.test.cc`,
  `.no_gpu.test.cc`; a `.shared.gpu_compile.test.cu`, label `no_gpu`, for every shared header), at most 50 ms in debug.
  Functional: every loop over generated or random input, every-thread replay, scene, run of 100 steps or more and
  batched comparison, in `tests/pressure/<what it exercises>.test.cc`, `TIER functional`, at the sizes given (at most 60
  s in release, inside the 1,800 s debug timeout; nobody cuts a size). "Identical" is every field by `ToFieldWords`
  (padding left out) and every double to the bit; a design row named `...Bytes` is written `..._SameFields`. Known-open
  (Ruling 5): the test is `DISABLED_`; a second entry `add_test(NAME <Suite>.<Name> COMMAND <program>
  --gtest_filter=<Suite>.DISABLED_<Name> --gtest_also_run_disabled_tests)` has `WILL_FAIL TRUE` and labels
  `cpu;pressure;functional;known_open`, and a line in `docs/known-open-physics.md`.
- **Gate.** Stage, `uv run python tools/check_commit.py`, commit: `--speed quick` while working (exit 3, never the
  gate), `commit` before each commit, `full` before a push; nine steps (format, rules, message, cpu debug, cpu release,
  tidy, paper, proof, cuda). The proof step runs only in a worktree with the Lean project (`FluidiTy-rebuild` or
  `FluidiTy-proof`); `FluidiTy-fix` runs the others with `--only`. GPU code compiles only in the colima container (the
  `cuda` step). Never `git stash`; no background process.
- **Git.** Local on `rebuild`; one push at the module end after a `full` gate (Task 83); CI read once per push; no pull
  request; `main` and other remote branches untouched. A fix is a new commit before the push, never a rebase. No
  trailer, tool or model name in a message; each commit gets its session note (`tools/add_session_note.py`), never
  pushed. Device code: last line `GPU: compiled, not run`. `main` is Y-up, read with `git show main:<path>`, never built
  or checked out; rotate with rows `{1,0,0},{0,0,-1},{0,1,0}`.
- **Implementer warnings.** (1) No local reuses a namespace constant's, member's or outer local's name (MSVC C4456 to
  C4459). (2) No `std::vector` range `insert`, `assign` or range constructor (C4530): `resize` and a loop. (3) Never
  `memcmp` a padded struct: field words. (4) No paper source line starts with `=`, `-`, `+` or `N.`. (5) No exceptions
  (only the CLI parser adapter has them); never `std::expected::value()`. (6) No name with refuse, band, tank, tile,
  slab, rows, family, margin, nudge, sample, gap, kernel, qualify, validate, provider, defect, or a `View` suffix.
- **Errors.** `PressureError` has 19 values, ending `kInternalFault`, `kOutOfMemory`; every failure of particles, grid,
  base and transfer is mapped in `failure_mapping.h` only. A state no input produces is `kInternalFault` in every build,
  listed under `Fails:`, reached by a test through a private form; never `kBadInput`, never an `assert` alone.
  `kOutOfMemory` also from a GPU half that cannot allocate its failure record (Ruling 12). The failure reported is the
  smallest step number, then cell place, then face place.
- **Validity marks (Rulings 2, 13, 18, 20).** `GeometrySnapshot` and `SolvedArrays` carry `step_try`: 0 before a write,
  the try on success. An input marked not valid (`step_try` or build number 0) or written by an older call is
  `kWrongStageOrder`, equations and ladder included; `kWrongGridVersion` only for another grid version or block count.
- **Order of sums (design 5 step 20).** A grid-wide total is one partial per cell block (places ascending), then
  `math::TreeSum` in block order (`block_sums.h`, Task 15, with the buffers' `sum_buffers`). A per-group total (blob,
  sealed gas blob, free solid, air pocket): per block its members ascending, then `TreeSum` over its block partials
  ascending. A per-cell sum is one thread, own term then members ascending. No floating-point atomics.
- **Constants:** `kMinLiquidShare = 0.05`; gradient floor `1e-8`; 18 curvature points; cap `+2` widths;
  `max_volume_error_rate = 2e-5` 1/s; `jump_error_fraction = 1e-3`; `max_iterations = 256`; progress read every 8;
  Jacobi `2/3`; direct solve at 32 coarse cells; `heat_ratio = 1.4`; atmosphere 101325 Pa; `min_radius_in_cells = 2`; 64
  bisections (volume correction, wave number).
- **Tolerances** (design 6): CPU against GPU, discrete values equal; geometry and equations `1e-12 scale + 1e-300`;
  velocity after a solve `2 max_volume_error_rate w + 1e-9 max|u|`; pressure that times `face_density pressure_distance
  / dt`. Batched against one piece: discrete equal, the build `_SameFields`, solves within those bounds; two cuts and a
  repeat `_SameFields`.
- **GPU.** `AGENTS.md` "Structure". Failures: an item offers `ToPressureFailureKey(step, place, detail)`, `atomicMin` on
  a per-call `PressureStatusRecord` (Task 17), then a second launch where the minimum's item writes the
  `PressureFailure`. A device task for operation `<op>` creates `<op>_gpu.h`, `<op>_gpu.cu`, `<op>.no_gpu.test.cc`
  (`GpuWithoutAGpu_IsRunOnCallFailed`), `tests/pressure/<op>_steps_in_every_thread_order.test.cc` (`cpu`:
  `grid/testing/thread_replay.h`, launch order and reverse, against the CPU) and `tests/pressure/<op>_on_gpu.test.cc`
  (`gpu`, results to `WriteResultDigest`, `OnGpu_MatchesCpu`, `OnGpuTwice_SameFields`); it measures its frames
  (`-Xptxas=-v`) and writes `k<Op>StackBytes` and `Read<Op>StackOnGpu` in `<op>_gpu.h`. Those files are its "device
  files" below.
- **Shared headers read on the device** (transfer Ruling 17): no `std::array`, no `<expected>`, no namespace-scope array
  indexed at run time (a `FLUIDITY_CPU_AND_GPU` function instead); a fixed-size member is a C array marked
  `NOLINTNEXTLINE(modernize-avoid-c-arrays)`. Bodies number their steps `// Step N:` with design 5's numbers.

## Before you start

On `rebuild` in `/Users/tychota/Documents/Code/openSource/FluidiTy-rebuild`: Foundation, contact, grid, particles and
transfer are built (`617d8bb1` holds Ruling 8's comment). Prove it, in a worktree with the Lean project:

```bash
cd /Users/tychota/Documents/Code/openSource/FluidiTy-rebuild && uv run python tools/check_commit.py --speed full
```

Expected: exit 0. Consumed names are in `src/fluidity/{base,grid,particles,transfer,contact}/*.h`,
`base/testing/base_support.h`, `grid/testing/{grid_support,thread_replay}.h`, `particles/testing/particles_support.h`.
The gate already runs every `*_test.py` under `reference/` (transfer Task 13a).

## Review Focus

1. **A sealed blob with a large carried pressure** (1e5 Pa), compatible only to rounding: no drift along the blob
   constant; the offset restores the mean. Pinned: Task 44 `SolvePressure,
   SealedCubeWithLargeCarriedPressure_KeepsMean`.
2. **Negative cell coordinates in the ladder merge** (`grid::ComputeBigCell` halves with a floor). Pinned: Task 41
   `BuildPressureLadder, NegativeCoordinates_MergeWithFloor`.
3. **The surface a hair above a cell centre:** `liquid_share` raised to 0.05 and counted. Pinned: Task 24
   `FindLiquidSurface, SurfaceJustAboveCentre_ShareRaisedAndCounted`.
4. **Which pressure an air end sees** (sealed gas blob, tracked gas one step late, enclosed resolved pocket, atmosphere;
   a grid edge is atmosphere). Pinned: Task 32 `BuildPressureEquations, AirEndPrecedence_GasThenPocketThenAtmosphere`;
   Task 55 `AirEndPrecedence_SealedBlobFirst`.
5. **A sealed blob cut by a batch boundary:** totals, mean and rank-one sums from block partials over every batch.
   Pinned: Task 82 `SolvePressureInBatches, SealedCubeCutIntoThree_WithinToleranceAndSameFieldsForEveryCut`; per range:
   Task 24 `FindLiquidSurface, TwoRangesEqualOneRange_SameFields`.

### Task 0: `math::Tanh`, `Sinh`, `Cosh` in base
**Kind:** definition. **Review:** Opus: are the three in the may-differ group, with both library paths? **Needs:** none.
**Touches:** `base/scalar_math.h`, `base/scalar_math.test.cc`, `base/testing/shared_math_runner_gpu.{h,cu}`. **Brief:**
Ruling 14 (design 4 "Foundation"). Beside `Exp`: `::tanh` under `__CUDACC__`, `std::tanh` otherwise; `Owns:` and the
group text say "may differ in the last bits"; the GPU runner adds them to `last_bits`. Unit: `Tanh, Half_IsClosedForm`
(`(e - 1) / (e + 1)`), `Tanh, EightHundred_IsOne` (exact), `Sinh, One_IsHalfOfEMinusInverse`, `Cosh,
One_IsHalfOfEPlusInverse` (`kLastBitsTolerance`), `Cosh, SquareMinusSinhSquare_IsOne` (0.3, 1, 3; 1e-12). Rejects:
`Tanh` as `Sinh / Cosh` (NaN at 800).
- [ ] Commit: `Add the hyperbolic functions to the shared math`.
### Task 1: Method paper: where the liquid is and the cell equation
**Kind:** numerics. **Review:** Opus: does each step of `<proc-find-liquid-surface>` match design 5 A, and are the signs
of `flow_imbalance` and the correction the design's? **Needs:** none. **Touches:**
`docs/method-paper/fluidity-method.typ`, `docs/glossary.md`. **Brief:** Design 1, 5 A to C, 8 items (1) to (6), 9, 11
decision 1. `<sec-liquid-surface>` after transfer's, then `<sec-pressure>` (`<eq:pressure>`, step 15 with its term
order; `<eq:correct>`, step 21), `<sec-tension>`, `<sec-pressure-law>`, `<sec-air-pockets>`;
`<proc-find-liquid-surface>` numbered 1, 1b, 2, 3, 3b, 4 to 8 with "fails when"; the six tetrahedra on the 0-7 diagonal,
the face split they induce, the 18 curvature points. Cite [21], [22], [23], [24], [26]; notation rows `p`, `V`, `A`,
`rho_f`, `d`, `dt`, `sigma`, `kappa`, `theta`, `K`, `J`. Glossary rows: curvature points (Ruling 6, design 9's text),
blob, air pocket, unknown frontier, `volume_error`, `equation_error`, `flow_imbalance`, the `CellGeometry` and
`FacePieceGeometry` words, `liquid_covered`, pressure law, `bulk_stiffness`, `squeeze_allowance`, `face_density`,
`velocity_per_pressure`, `flow_per_pressure`, `reference_pressure`, `added_volume_rate`, `carried_pressure`, `blob_id`,
`BlobHistory`, gas amount, vented, enclosed; design 9's "never say".
- [ ] Commit: `Describe where the liquid is and the pressure equation of one cell`.
### Task 2: Method paper: the solve, the check, the open sea, gas and two liquids
**Kind:** numerics. **Review:** Opus: does `<proc-solve-pressure>` match steps 13 to 21, with one stop rule for every
solve? **Needs:** Task 1. **Touches:** `docs/method-paper/fluidity-method.typ`, `docs/glossary.md`. **Brief:** Design 5
C to E, step 1b, 8 items (7) to (11). `<sec-pressure-solve>`: conjugate gradient with one ladder pass (cite [25], [6]),
merge by size level then `cell_coord / 2` with a floor, never across a blob, plain sums, Jacobi 2/3, direct solve at 32
cells with one cell grounded, fixed-order sums; the check from the corrected velocity only, shared with the joint solve
(cite [9]) and gas; the volume budget. `<sec-open-sea>`: ramp `x^2 (3 - 2x)`, weight `1 - exp(-ramp rate dt)`,
second-order wave with return current, `omega^2 = g k tanh(k depth)` (cite [20]). Gas reuse and gas one step late at air
ends. Two liquids: one distance per material, `(d_a - d_b) / 2`, the delivered sharp boundary. `<proc-solve-pressure>`
numbered 13 to 21. Glossary: ladder, rung, `connection_scale`, `own_weight`, push, `MaterialBoundary`, `low_share`.
- [ ] Commit: `Describe the pressure solve, its check and the open sea`.
### Task 3: Method paper: coupling inside the solve, and solving in batches
**Kind:** numerics. **Review:** Opus: do the three coupling equations match C2 (a), (b), and are there 3 sweeps per
iteration, 4 with a sealed blob? **Needs:** Task 2. **Touches:** `docs/method-paper/fluidity-method.typ`,
`references.typ` (only absent entries), `docs/glossary.md`. **Brief:** Design 5 C2, F, 8 items (12), (13).
`<sec-coupled-solve>`: why a lagged push is unstable when the added mass exceeds the body's (Banks, Henshaw and
Schwendeman 2014; Robinson-Mosher et al. 2011), `<eq:material-face>` (`dt A^2 / m`, Fang et al. 2020's split),
`<eq:sealed-gas-row>` (`V / (heat_ratio p0 dt)`; Aanjaneya 2013, Patkar et al. 2013), `<eq:sealed-gas-elimination>`,
what stays one step late, the joint solve's unknowns (A24, A26, A27), the material's own stiffness left out.
`<sec-solve-in-batches>`: what stays on the processor, one arithmetic, the two sum rules, labels joined, rung 1 by
block, the sweeps, option (ii) rejected (Smith, Bjorstad and Gropp 1996); the six steps of
`<proc-solve-pressure-in-batches>`. Glossary: blocking-material face, sealed gas blob, face mass, solve batch, sweep,
batched layout, per-group total.
- [ ] Commit: `Describe the coupled and the batched pressure solves`.
### Task 4: Figures of the pressure section
**Kind:** mechanical. **Review:** Sonnet, scoped to: each figure shows what design 8 lists; labels resolve; no overlap.
**Needs:** Task 3. **Touches:** `docs/method-paper/figures/pressure_{partly_filled_cell,face_piece_flow,air_pockets,
ladder,coupled_faces,solve_batches}.typ`, `docs/method-paper/fluidity-method.typ`. **Brief:** Design 8; load
`drawing-with-cetz`, use `figure_style.typ`; six figures, each caption saying the one thing to see:
`<fig-partly-filled-cell>` (a slanted solid, the liquid plane, the six tetrahedra, one clipped piece and its diagonal),
`<fig-face-piece-flow>` (a big cell beside four small ones, flow and `pressure_distance` per piece, an air end with
`liquid_share`), `<fig-air-pockets>` (enclosed, vented, unknown frontier, a missing block touching a solid),
`<fig-pressure-ladder>` (rungs 0 to 2, siblings first, the gather), `<fig-coupled-faces>` (a column under a snow layer
beside a sealed gas node), `<fig-solve-batches>` (sweeps A to D over three batches, rungs between B and C, copies).
- [ ] Commit: `Draw the pressure figures`.
### Task 5: Errors, messages and the failure mapping
**Kind:** mechanical. **Review:** Sonnet, scoped to: 19 values in order, names, the asserted layout, every line of
design 3's mapping against the test's table. **Needs:** Task 1. **Touches:** `pressure_error.h`,
`pressure_error_message.{h,cc}`, `failure_mapping.h`, `pressure_error_message.test.cc`, `failure_mapping.test.cc`,
`CMakeLists.txt` (new), root `CMakeLists.txt`, `tests/CMakeLists.txt`, `tests/pressure/CMakeLists.txt` (new). **Brief:**
Design 3 `pressure_error.h`, `failure_mapping.h`; Rulings 1, 11, 12. Plan decision: `PressureFailure` `static_assert`
size 32, offsets 0, 4, 8, 16, 24 (another: stop BLOCKED). `ToPressureFailure` of `ParticlesFailure`, `GridFailure`,
`(BufferError, std::uint64_t bytes_asked)`, `RunOnError` (a `grid::CheckGridVersion` failure maps as a `GridFailure`);
`kNone` asserts; a value outside the enumerators is `kInternalFault`. Unit: rows `ToName, EveryError`,
`ToPressureFailure, EveryMappedValue` (one hand table of every enumerator but `kNone`); `ToMessage,
EveryError_IsDistinctAndNotEmpty`; `PressureFailure, Default_HasNoIndexes`. Rejects: `kSizeMismatch` to `kBadInput`;
`kGroupingStale` to `kWrongStageOrder`.
- [ ] Commit: `Add the errors of the pressure module`.
### Task 6: Snapshot types and face clipping
**Kind:** numerics. **Review:** Opus: is a corner area the integral of its barycentric weight over the blocked part?
**Needs:** Task 5. **Touches:** `geometry_snapshot.h`, `viscosity_geometry.h`, `geometry_clip_math.h`,
`geometry_clip_math.test.cc`, `tests/pressure/blocked_corner_areas_on_random_corners.test.cc`. **Brief:** Design 3
`geometry_snapshot.h`, `viscosity_geometry.h`, `ComputeBlockedCornerAreas`; 5 steps 4, 5; port the idea of
`main:native/include/fluidity/base/liquid_boundary_geometry_math_3d.h:767-847` (face mode) without 64-epsilon checks.
Plan decisions (shared): `kMinLiquidShare`; `FaceAreas { open_area; air_open_area; }`, `ComputeFaceAreas(const double
distance_to_surface[4], const double distance_to_solid[4], double area)` over triangles {0,1,3}, {0,2,3}; `LiquidShare {
share; was_raised; }`, `ComputeLiquidShare(distance_liquid, distance_other)` in `[0.05, 1]`. Unit, piece 0.1 m:
`ComputeFaceAreas, NoSolidLiquidPlaneAcross_SplitsAreaExactly` (vertical, `z - 0.037`: air open `0.1 * 0.063`, open
0.01, 1e-12), `AllSolidDistancesZero_IsClosed`, `SlantedSolid_MatchesPolygonClip` (`x + y - 0.13` normalised,
Sutherland-Hodgman in the test); `ComputeLiquidShare, NearZero_IsRaisedAndFlagged` (`(-1e-9, 0.1)`: 0.05),
`OtherSideAlsoNegative_IsCappedAtOne`; `ComputeOpenFraction, HalfOpen_IsHalf`; `CellEighthGeometry, Size_Is96Bytes` (and
24). Functional: row `SumsToBlockedArea` (1,000 sets in `[-1, 1]`, `SplitMix64{kTestSeed}`, 1e-14 area). Rejects: an
area from the share of open corners.
- [ ] Commit: `Add the liquid geometry types and face clipping`.
### Task 7: Cell volumes and the split check
**Kind:** numerics. **Review:** Opus: which corner sets does the split rule call two parts? **Needs:** Task 6.
**Touches:** `geometry_clip_math.h`, `geometry_clip_math.test.cc`. **Brief:** Design 5 steps 2, 3, 8; finding 3.1; port
`liquid_boundary_geometry_math_3d.h:652-655, 767-847` (cell mode). Plan decisions (shared): tetrahedra `{0,1,3,7}
{0,1,5,7} {0,2,3,7} {0,2,6,7} {0,4,5,7} {0,4,6,7}` from `int ToTetrahedronCorner(int tetrahedron, int vertex)` (a local
table); `CellVolumes { filled_volume; air_volume; open_volume; }`, `ComputeCellVolumes(const double[8], const double[8],
double cell_width)`; `CheckCellSplitBySolid` (two groups of open wet corners joined only along open edges); at most 8
clip vertices. Unit, `w = 0.1`: `ComputeCellVolumes, FlatSurfaceNoSolid_IsExactLayer` (`z - 0.037`: `0.1 * 0.1 * 0.037`,
open 1e-3; 1e-12), `FlatSurfaceAndSlantedSolid_MatchPrism` (solid `(x + z - 0.12) / sqrt(2)`: a 2D clip times 0.1),
`AllSurfaceDistancesZero_HoldsNoLiquid`; `CheckCellSplitBySolid, TwoWetCornersSeparatedBySolid_IsSplit` (0 and 7 wet and
open, six solid), `OneConnectedOpenPart_IsNone`. Rejects: a volume from the share of wet corners.
- [ ] Commit: `Add cell clipping into liquid, air and solid`.
### Task 8: Cell eighths and the liquid-covered centres
**Kind:** numerics. **Review:** Opus: does each clipped part go to the eighth it lies in? **Needs:** Task 7.
**Touches:** `geometry_clip_math.h`, `geometry_clip_math.test.cc`,
`tests/pressure/cell_eighths_on_random_fields.test.cc`. **Brief:** Design 5 step 3b. Plan decisions (shared):
`ComputeCellEighthVolumes(..., double filled_volume_in_cell_eighth[8])`; `CoveredPart { centre_offset; area; }`,
`ComputeLiquidCoveredSolid`; `ComputeLiquidCoveredOpenCentre(const double[4], const double[4], double area, Axis)` (the
piece centre when empty). Unit, `w = 0.1`: `ComputeCellEighthVolumes, FlatSurfaceAtThreeQuarters_IsExact` (`z = 0.075`:
low four 1.25e-4 m3, high four 6.25e-5; 1e-12), `ComputeLiquidCoveredSolid, FlatFloorUnderLiquid_CentreAndAreaExact`
(solid `z - 0.02`, surface `z - 0.07`: area 0.01, centre (0.05, 0.05, 0.02)), `ComputeLiquidCoveredOpenCentre,
EmptyPart_IsPieceCentre`. Functional: `ComputeCellEighthVolumes, SumEqualsFilledVolume` (500 seeded fields, 1e-15
`w^3`). Rejects: eighths by corner share.
- [ ] Commit: `Add the liquid in each cell eighth`.
### Task 9: Surface tension formulas
**Kind:** numerics. **Review:** Opus: recompute both step limits; is the point order the glossary's? **Needs:** Task 5.
**Touches:** `surface_tension.h`, `surface_tension.test.cc`. **Brief:** Design 3 `surface_tension.h`, 5 steps 6, 7;
Ruling 6; port `liquid_boundary_geometry_math_3d.h:667-729` (Y-up, x fastest: rotate). Plan decisions:
`kMinSurfaceGradient = 1e-8`; `ToCurvaturePointOffset(int point)` gives `(dz, dy, dx)` in `{-1,0,1}^3`, z slowest,
without `(0,0,0)` and the eight with no zero. Unit: row "Step limit" `WaterAt35Millimetres_Is0p2165` (densities 0, 1000,
sigma 0.0728, w 0.035; 1e-4; exact 0.216487), `WaterAtOneMillimetre_Is1p0455e3`; `ComputeSurfaceCurvature,
SphereDistances_AreTwoOverRadius` (R 8 w: 2 %; 16 w: 0.5 %), `PlaneDistances_AreZero` (`< 1e-12 / w`),
`FlatField_IsSurfaceDirectionUnclear`. Rejects: no `n (H n)` term (3/R).
- [ ] Commit: `Add surface curvature and its step limit`.
### Task 10: The pressure law and the gas law of a pocket
**Kind:** numerics. **Review:** Opus: recompute `K0` and the Tait stiffness at 1e7 Pa. **Needs:** Task 5. **Touches:**
`pressure_law.h`, `air_pocket_math.h`, their `.test.cc`. **Brief:** Design 3 `pressure_law.h`,
`ComputeAirPocketPressure`, 5 step 12; port `main:native/src/liquid_eos.cc:27-85`, `liquid_cavity.cc:14, 24-41, 104-151`
(no `frexp`). Plan decisions: `ComputeGasAmount`, `ComputeEquivalentRadius`, `ComputeAirPocketStepLimit`; non-finite
input `kBadInput`. Unit, 1000 kg/m3 and 1500 m/s (`K0 = 2.25e9`): `SteadyStiffness_RoundTrip` (p in {-1e5, 0, 1e4, 1e7}:
ratio `exp(-p / K0)`, density `1000 / ratio`, stiffness `K0`; 1e-13), `StiffensUnderPressure_RoundTrip` (`(1 + 7 p /
K0)^(-1/7)`, `K0 + 7 p`), `InfiniteSoundSpeed_IsCannotBeSqueezed`, `CannotBeSqueezed_HasInfiniteStiffness`,
`TaitBelowLowestPressure_IsOutOfRange` (`-K0 / 7`); row "Air pocket law" `HalfVolume_IsTwoToTheHeatRatio`
((1e-3, 101325) at 5e-4) and `ComputeGasAmount, MergeOfTwoPockets_Adds` ((1e-3, 101325), (2e-3, 120000));
`ComputeEquivalentRadius` (0.02), `ComputeAirPocketStepLimit, MatchesFormula` (0.02, 1000, 101325). Rejects: Tait
stiffness `K0`.
- [ ] Commit: `Add the pressure law and the gas law of an air pocket`.
### Task 11: Connection and cell formulas
**Kind:** numerics. **Review:** Opus: recompute the series density. **Needs:** Task 5. **Touches:**
`cell_equation_math.h`, `cell_equation_math.test.cc`. **Brief:** Design 5 steps 13, 14, 21; port
`mac_pressure_3d_arithmetic.h:110-146, 174-245, 440-503` without the representability checks. Plan decisions (shared):
`ComputeFaceDensity(density_low, share_low, density_high, share_high)`; `ConnectionCoefficients { velocity_per_pressure;
flow_per_pressure; }`, `ComputeConnectionCoefficients(open_area, face_density, pressure_distance, step_duration)`;
`ComputeSqueezeAllowance` (0 at +infinity); `ComputeVelocityAfterPressure(before, per_pressure, low, high, jump)`;
`ComputeVolumeErrorOfCell`. Unit: `ComputeFaceDensity, SameDensity_IsThatDensity`, `SeriesOfTwo_IsDistanceWeighted`
((1000, 0.05, 800, 0.025): 2800/3, 1e-15), `ComputeConnectionCoefficients, MatchDefinition` (0.25, 1, 0.75, 1: 4/3,
1/3), `ComputeSqueezeAllowance, InfiniteStiffness_IsZero`, `ComputeVelocityAfterPressure, PushesFromHighToLow`
(`-(4/3)(1.375 - 1.75) = 0.5`), `ComputeVolumeErrorOfCell, CarriedPressureCancels`. Rejects: the jump with the wrong
sign.
- [ ] Commit: `Add the coefficients of one pressure connection`.
### Task 12: Equation types and the free-solid inverse mass
**Kind:** numerics. **Review:** Opus: is every type device-safe, and `G` symmetric to the bit? **Needs:** Task 11.
**Touches:** `pressure_equation_types.h`, `free_solid_guide_math.h`, their `.test.cc`. **Brief:** Design 3 the list at
`pressure_equation_types.h` (Ruling 15) and `free_solid_guide_math.h`; Rulings 9, 20. `ComputeGuidedInverseMass` ships
the six axis columns: `G = diag(I / mass, inertia_at_start^-1)` by a Cholesky in a fixed loop order; mass not `> 0`, a
value not finite or a pivot not `> 0`: `kBadInput`; `sizeof(GuidedInverseMass) == 288`. `ComputeGuidedSolidMotion` is
the guided group's. Unit: row `SixAxisColumns_IsInverseMass` (box 0.1 m, 0.5 kg, inertia `R diag(8.3333e-4, 1.0e-3,
1.2e-3) R^T`, R 30 degrees about z; against the adjugate; the row's 1e-15), `MassZero_IsBadInput`, `Symmetric_ToTheBit`;
`PressureEquationTypes, Sizes_AreMeasuredAndWritten`. Rejects: a 6 x 6 inverse that is not symmetric.
- [ ] Commit: `Add the pressure equation types and the free-solid inverse mass`.
### Task 13: The open-sea wave
**Kind:** numerics. **Review:** Opus: does the bisection bracket hold the root? **Needs:** Task 0, Task 5. **Touches:**
`open_sea_math.h`, `open_sea.h`, `open_sea_cpu.cc`, `open_sea_math.test.cc`, `open_sea.test.cc`. **Brief:** Design 3
`open_sea.h`, 5 E; port `main:native/src/ocean_boundary_3d.cc:14-140` (Z-up). Plan decisions (shared):
`ComputeWaveNumber` (64 bisections of `x tanh x = omega^2 depth / g`, bracket `[0, q + 2 sqrt(q)]`),
`ComputeRelaxationWeight` (`-Expm1(-ramp rate dt)`), `ComputeStokesWave` with plain coefficients; `ReadyOpenSea`
copyable. Unit: row "Open sea" `ComputeWaveNumber, SatisfiesDispersion` (depth 0.5, period 1.2, g 9.81: 1e-10);
`ComputeRelaxationWeight, ZoneEdges` (0; x 1, rate 2, dt 0.01: `1 - exp(-0.02)`); `ComputeOpenSeaWave,
ZeroHeight_IsStillWaterAtRest`, `SmallHeight_IsFirstOrderWave` (height 1e-6, depth 0.5, period 1.2: surface `0.5 +
0.5e-6 cos(k x - omega t)`, horizontal velocity `(H/2) omega cosh(k (z + d)) / sinh(k d) cos(...)`, 4 positions x 3
times, `k` by the test's own bisection, 1e-9 of the amplitude); `BuildOpenSea, SecondHarmonicTooLarge_IsBadInput` (above
0.25), `DirectionNotHorizontal_IsBadInput`. Rejects: the deep-water `k`.
- [ ] Commit: `Add the open-sea wave`.
### Task 14: Open-sea relaxation on the CPU and the GPU
**Kind:** device. **Review:** Opus: is the zone position measured along the side's axis? **Needs:** Task 13, Task 18.
**Touches:** `open_sea.h`, `open_sea_relaxation_cpu.cc`, `open_sea_relaxation_steps.h`, `open_sea_relaxation.test.cc`,
device files of `open_sea_relaxation`. **Brief:** Design 3 `ApplyOpenSeaRelaxation` (`Used by: solids::DriveWaves`), 5
E; port `ocean_boundary_3d.cc:142-156, 184-221`. Unit, `BuildBoxGrid` 8 x 1 x 1 of 0.1 m from x 0, open sea `kLeft`,
outlet `kRight`, zones 0.2: row "Open sea" `FaceAtZonePositionOne_IsLerpToWave` (rate 3, dt 0.01, 1e-13),
`OutletFace_PullsTowardRest`, `FaceOutsideZones_IsUnchanged`, `ZeroRate_TurnsZoneOff`,
`VelocityOfOtherGridVersion_IsWrongGridVersion`; device files (`OnGpu_MatchesCpu` 1e-12 scale). Rejects: a zone measured
along X for a `kFront` side.
- [ ] Commit: `Relax face velocities in the open-sea zones`.
### Task 15: Block sums
**Kind:** numerics. **Review:** Opus: trace the hand case through partials and tree. **Needs:** Task 5. **Touches:**
`block_sums.h`, `block_sum_steps.h`, `block_sums_cpu.cc`, `block_sums.test.cc`. **Brief:** Design 5 step 20; finding 6.3
(before every user). Plan decisions: shared `ComputeBlockPartial` and `ComputeGroupBlockPartial`; CPU
`ComputeBlockPartials`, `ComputeTotalOfBlocks(const Buffer<double>&, std::uint32_t block_count, SumBuffers&)`
(`ComputeTreeSum`), `ComputeGroupTotals`. Unit: `ComputeTotalOfBlocks, TwoBlockPartials_AreAddedByTheTree` (block 0
`{1e16}`, block 1 `{-1e16, 1}`: 0; one running sum gives 1), `ComputeGroupTotals,
GroupAcrossTwoBlocks_IsTreeOfItsPartials` (three groups, hand values), `EmptyGroup_IsZero`. Rejects: one running sum;
one thread per group over its members.
- [ ] Commit: `Add the block sums every pressure total uses`.
### Task 16: Buffer sizes and the memory estimate
**Kind:** mechanical. **Review:** Sonnet, scoped to: one entry per buffer with `sizeof`, the working-buffer entries, the
hand byte counts. **Needs:** Task 6, Task 12. **Touches:** `pressure_buffers.h`, `pressure_memory_estimate.{h,cc}`,
`pressure_memory_estimate.test.cc`. **Brief:** Design 3 `BufferSizes`, `ComputeBufferBytes`,
`BuildPressureMemoryEstimate` (one piece; Task 53 adds A18, Task 71 the batched layout); 6 arrays; findings 2.2, 2.13.
Entries `pressure: <what>` (`kOneStepTry`, `kRunOn`, `sizeof`): corner distance liquid, solid; one-material corner and
centre distances (copies `max_boundary_materials`); cell geometry, centre distance, distances at curvature points; face
piece geometry; cell eighths, face piece centres (viscous only); material boundaries; cell equations, equation of cell,
first equation of block; connections, offsets, pairs; ladder weights (copies 2); direct-solve factors
(`max_direct_solve_values`, default `32 max_cells`); solve vectors (copies 7); labels, blobs, block partials; air pocket
keys and order (16 per cell); guided inverse mass (288 per free solid, filled with `M^-1`), impulse sums (48); progress
record (64). Sum and order buffers: one `kGivenCount` entry each, `bytes_each` 1, `given_count` their size at `max_cells
/ 64` values and `max_face_pieces` items. Unit: `ComputeBufferBytes, EqualsSumOfMemoryEstimate` (10 blocks, flags on and
off, both `RunOn`), `WorkingBufferEntries_MatchBaseSizes`, `ViscousFlag_AddsEighthsAndCentres` (`640 * 96 + 2400 * 24`);
row `BuildPressureMemoryEstimate, OnGpuEntries_CountedWithoutAGpu`. Rejects: packed sizes.
- [ ] Commit: `Add the pressure memory estimate`.
### Task 17: Building the buffers and the status record
**Kind:** integration. **Review:** Opus: do handed-out bytes equal the estimate per `where`? **Needs:** Task 16.
**Touches:** `pressure_buffers.h`, `pressure_buffers_cpu.cc`, `pressure_buffers_access.h`, `pressure_status_record.h`,
`pressure_buffers.test.cc`. **Brief:** Design 3 `BuildPressureBuffers` (both blocks, A58), 6 "Failures on the GPU";
findings 3.2, 2.14 (the design's `unique_ptr` kept). The build walks the entries in order; marks and build number 0;
private accessors in `pressure_buffers_access.h`. Plan decision (shared): `PressureStatusRecord { std::uint64_t
failure_key; std::uint64_t count; }` (16 B), `kNoFailureKey = ~0`, `ToPressureFailureKey(step, place, detail) = (step
<< 56) | (place << 24) | detail` (detail at or above 2^24: `kInternalFault`). Unit, 10 blocks:
`OnCpu_WorkingBuffersMatchEntries` (sum 0 bytes, order `4 * 2400 + 8192`), `CellsNotAMultipleOf64_IsBadInput`; design
rows `IntoRunMemory_HandsOutExactlyTheEstimate` (one piece; Task 71 adds the batched case),
`RunMemoryOneByteShort_IsOutOfMemory`; `PrivateForm_SizeMismatch_IsInternalFault`. Rejects: a walk that skips an entry.
- [ ] Commit: `Build the pressure buffers from their estimate`.
### Task 18: Test scenes: grids, layers, particles and field words
**Kind:** integration. **Review:** Opus: does each grid hold the blocks its test says, and do ids follow add order?
**Needs:** Task 17. **Touches:** `testing/pressure_scenes.{h,cc}`, `testing/pressure_scenes.test.cc`. **Brief:** Design
7 "Where the tests live"; Rulings 4, 19; findings 1.5, 1.6, 2.3, 4.1 to 4.3. Each grid takes `RunOn` and returns
`std::expected<grid::TestGrid, grid::GridFailure>` (`grid::BuildTestGrid`): `BuildBoxGrid(RunOn, Vec3 origin, double
cell_width, grid::CellCoord cell_count)`, `BuildTwoLevelGrid(RunOn, origin, small_cell_width, big_cell_count,
contact::DomainBox split_box)` (big cells centred in the box split; negative origins allowed), `BuildTallBoxGrid(RunOn,
cell_width, cell_count)`; `CountBlocksInLargestLayer`; `BuildCellEighthParticles(RunOn, grid, z_limit, materials)` (8
per cell below the limit at `+-w/4`, the cell's `size_level`, ids from add order, grouped); `PressureBuffersHeld {
RunMemory run_memory; std::optional<RunMemory> cpu_run_memory; std::unique_ptr<PressureBuffers> buffers; }`,
`BuildHeldPressureBuffers(sizes, run_on)`; `ToFieldWords` of the failure, geometry, equation types and of their arrays
over a range. Unit: `BuildTwoLevelGrid, SplitBox_GivesBothLevels`, `BuildTallBoxGrid,
EightByEightBySixtyFour_Has64Blocks` (largest layer 4), `BuildCellEighthParticles, EightPerCell`, `ToFieldWords,
PaddingDiffers_FieldsEqual`.
- [ ] Commit: `Add the scenes the pressure tests share`.
### Task 19: Which corner places hold a value, stated per range
**Kind:** definition. **Review:** Opus: is the reference independent of the rule (no fill driven by cells) and complete
(border blocks, another size level, two blocks)? **Needs:** Task 18. **Touches:**
`testing/corner_places_reference.{h,cc}`, `testing/corner_places_reference.test.cc`. **Brief:** Design 3
`SurfaceDistances::at_corners`, 4 "From the grid as built"; finding 6.5. Reference: for every block of a piece (range
and border) and each of its 125 lattice places, `grid::ComputeCornerPosition` and the function there;
`FindFirstCornerDifference(expected, actual, piece, whole)` matches places by position. Unit, `BuildTwoLevelGrid` 4 x 4
x 4 big cells of 0.1 m split in `[0.2, 0.4)^3`, range one block, plane `z = 0.23`: the reference agrees with the whole
grid everywhere; "cells of the range only" misses a corner kept in a border block; "same size level only" misses one.
Task 21 makes `ComputeDistanceToSurface` pass it, Task 22's `BuildSolidFromFunction` too.
- [ ] Commit: `State which corner places a range writes`.
### Task 20: Which cells get curvature points, stated per cell
**Kind:** definition. **Review:** Opus: is the reference independent of `FindFacePieces` and complete (size steps both
ways, a grid edge, one-material fields)? **Needs:** Task 18. **Touches:** `testing/curvature_cells_reference.{h,cc}`,
`testing/curvature_cells_reference.test.cc`, `tests/pressure/curvature_cells_on_random_grids.test.cc`. **Brief:** Design
3 `around_surface_cells`, 5 steps 1b, 6; finding 6.5. Rule (plan decision): all liquids, centre `< 0` with a face
piece's other cell, or a grid edge, at `>= 0`; one material with `surface_tension_max > 0`, every cell with `|centre| <
2` widths. Reference from `grid::GeometricGrid` boxes: two cells touch when their boxes share a face of positive area; a
box face on the outside is a grid edge. Unit: a sphere `R = 0.15` centred on a size step; functional the first 100 of
`BuildShuffledRandomGrids()`, plane `z = 0.37 h`; the checker names "same size level only" and "six neighbours by
coordinate". Task 21 makes the stage pass it.
- [ ] Commit: `State which cells get curvature points`.
### Task 21: `ComputeDistanceToSurface` on the CPU
**Kind:** numerics. **Review:** Opus: trace a coarse cell's corner to its particle and radius; is the check order
transfer's? **Needs:** Task 9, Task 19, Task 20. **Touches:** `liquid_surface.h`, `distance_to_surface_cpu.cc`,
`distance_to_surface_steps.h`, `liquid_surface.distance.test.cc`, `tests/pressure/distance_to_surface_sets.test.cc`.
**Brief:** Design 3 `liquid_surface.h` through `ComputeDistanceToSurface`, and `SolidCoverage` (plan decision: declared
here); 5 steps 1, 1b, 6; Rulings 2, 6, 11. Checks in the design's order; geometry mark 0 before the liquid field's first
write. `radius_p = particle_radius_in_cell_widths * ComputeCellWidth(frame, size_level)` (one product); cap at the
stored level's width; the 27 `same_size_level_blocks` plus `bigger_block` and `smaller_blocks`; corners by Task 19,
points by Task 20. Tests, unit, `BuildBoxGrid` 8^3 of 0.05 m, lattice in `z < 0.2`, radius 0.25 widths:
`OneParticle_IsDistanceMinusRadius`, `FarFromParticles_IsCappedAtTwoWidths`, `UncountedMaterial_IsNotRead`,
`OneMaterialField_LeavesAllLiquidsFieldUntouched`, `MoreMaterialFieldsThanBuffers_IsBadInput`,
`SurfaceTensionZero_HasNoCurvaturePoints`, `RadiusInWidthsNotPositive_IsBadInput`,
`ParticleMovedAfterGrouping_IsParticlesNotGrouped`, `PrivateForm_PositionOutsideGrid_IsInternalFault`; design row
`ParticlesSizedToTheirCell_NoAirInsideCoarseCells`. Functional: Tasks 19, 20 checks; `ParticleOrderPermuted_SameFields`.
Rejects: one radius in metres (`+0.0183012702`).
- [ ] Commit: `Compute the distance to the liquid surface from particles`.
### Task 22: Test scenes: surfaces, solids and snapshots from functions
**Kind:** integration. **Review:** Opus: does `BuildSolidFromFunction` write every lattice place? **Needs:** Task 21.
**Touches:** `testing/pressure_scenes.{h,cc}`, `testing/pressure_scenes.test.cc`. **Brief:** Plan decisions:
`SurfaceArrays` (`.distances()`) and `BuildSurfaceFromFunction(grid, double (*)(Vec3, const void*), const void*,
surface_tension_max)`; `SolidArrays` (`.coverage()`) and `BuildSolidFromFunction(grid, distance, normal_velocity,
context)`; `DistanceToOpenTopBox`; `SnapshotArrays`, `BuildEmptySnapshot(grid, step_duration, step_try)` (all `kSolid`).
Planes and spheres are test inputs (design 5 step 1). Unit: `PlaneAtCorners_IsExact`, `OpenTopBox_WallsAreZero`,
`EveryLatticePlaceWritten` (Task 19's checker).
- [ ] Commit: `Add analytic surfaces and solids to the pressure scenes`.
### Task 23: `ComputeDistanceToSurface` on the GPU
**Kind:** device. **Review:** Opus: is the same-bits promise true? **Needs:** Task 21. **Touches:**
`distance_to_surface_cpu.cc`, `distance_to_surface_steps.h`, `liquid_surface.h`, the device files of
`distance_to_surface`. **Brief:** One thread per corner, centre and point; points compacted in cell order by
`BuildGroupsByDestination` with `order_buffers`. Plan decision: same bits unless NaN (minima of exact differences and
`math::Length`), stated in the docstring. Device files over Task 21's scenes; `gpu` compares with
`CheckSameBitsOrBothNaN`.
- [ ] Commit: `Compute the distance to the surface on the GPU`.
### Task 24: `FindLiquidSurface` on the CPU: cells and face pieces
**Kind:** numerics. **Review:** Opus: trace a piece at a size step through areas and distance; is the mark 0 on every
failure? **Needs:** Task 7, Task 22. **Touches:** `liquid_surface.h`, `liquid_surface_cpu.cc`, `liquid_surface_steps.h`,
`liquid_surface.test.cc`, `tests/pressure/liquid_surface_geometry.test.cc`. **Brief:** Design 3 `LiquidSurfaceInputs`,
`FindLiquidSurface`; 5 steps 2 to 5, 8; port `main:native/src/liquid_boundary_geometry_3d.cc:765-1072, 1077-1286`
without obstacles, freezes, override. Plan decisions: `kLiquid` (centre `< 0`, filled `> 0`), else `kSolid` (open 0),
else `kAir`; a grid edge with open area is `kLiquidToAir` (share 1, half width); `kLiquidToSolid` for a `kSolid` cell or
open 0. Tests, unit (`BuildBoxGrid` 0.1 m): `SolidOfOtherGridVersion_IsWrongGridVersion`, `StepTryZero_IsBadInput`,
`ThinSolidWallInCell_IsCellSplitBySolid`, `SolidVolumeRate_IsBlockedAreaTimesNormalVelocity`,
`PrivateForm_FacePlacePastTheGrid_IsInternalFault`, Review Focus 3 (H centre + 1e-9). Functional, both grids: design row
"Clipping, flat surface" (`FlatSurface_VolumesAndAreasExact` H 0.137, `FlatSurfaceSlantedSolid_MatchesPolyhedra`,
`BigFace_EqualsSumOfItsFourPieces`), row `AllZeroMask_IsNoLiquid`, Review Focus 5. Rejects: a big face clipped along the
other diagonal.
- [ ] Commit: `Find the liquid cells and the open area of every face piece`.
### Task 25: `FindLiquidSurface` on the CPU: curvature and the step limit
**Kind:** numerics. **Review:** Opus: is the limit the smallest over surface cells? **Needs:** Task 24. **Touches:**
`liquid_surface_cpu.cc`, `liquid_surface_steps.h`, `liquid_surface.test.cc`,
`tests/pressure/liquid_surface_curvature.test.cc`. **Brief:** Design 5 steps 6, 7. Plan decision: `rho_low + rho_high`
is `0 + lightest_density`. Unit: `StepLongerThanLimit_IsStepTooLongForSurfaceTension` (magnitude the step, limit the
limit), `FlatDistanceAtSurfaceCell_IsSurfaceDirectionUnclear`; functional, sphere R 8 w, w 1 mm, centre a corner plus
(0.3, 0.1, 0.2) w, sigma 0.0728, 1000: `SphereSurfaceCells_CurvatureNearTwoOverRadius` (2 %; others 0),
`StepLimit_IsSmallestOverSurfaceCells` (+infinity at sigma 0). Rejects: the limit over all cells.
- [ ] Commit: `Add surface curvature to the liquid snapshot`.
### Task 26: `FindLiquidSurface` on the CPU: cell eighths and centres
**Kind:** numerics. **Review:** Opus: is the world centre the low corner plus the offset? **Needs:** Task 8, Task 24.
**Touches:** `liquid_surface_cpu.cc`, `liquid_surface_steps.h`, `liquid_surface.test.cc`. **Brief:** Design 5 step 3b;
row "Cell eighths and centres", both grids, the stage over one block: `CellEighths_SumToFilledVolume` (H 0.013, 0.05,
0.087 in a 0.1 m cell, slanted solid; Task 8's clip, 1e-12), `CoveredCentresAndArea_Exact`,
`WithoutViscosity_EighthsAndCentresNull`. Rejects: centres in cell coordinates.
- [ ] Commit: `Add the liquid in each cell eighth for viscous scenes`.
### Task 27: `FindLiquidSurface` on the GPU
**Kind:** device. **Review:** Opus: are the count and limit block reductions then an integer sum and an exact minimum?
**Needs:** Task 25, Task 26, Task 23. **Touches:** `liquid_surface_cpu.cc`, `liquid_surface_steps.h`, the device files
of `liquid_surface`. **Brief:** Design 6: clip cells, clip pieces, eighths and centres, curvature, one GPU function
each. Device files over Tasks 24 to 26 scenes, phase by phase; `gpu` adds `OnGpuFailure_ReportsTheCpuFailure`.
- [ ] Commit: `Find the liquid surface on the GPU`.
### Task 28: `FindMaterialBoundaries` on the CPU
**Kind:** numerics. **Review:** Opus: trace a crossed piece's `low_share`, density and curvature sign. **Needs:** Task
25, Task 12. **Touches:** `material_boundary.h`, `material_boundary_cpu.cc`, `material_boundary_steps.h`,
`material_boundary.test.cc`, `testing/pressure_scenes.{h,cc}`, `tests/pressure/material_boundary_shapes.test.cc`.
**Brief:** Design 3 `material_boundary.h` (delivered, no exclusion), 5 step 1b; port
`main:native/src/liquid_eos_sensor_3d.cc:289-435`, `liquid_boundary_geometry_3d.cc:1175-1235`. Scenes gain
`BuildTwoLiquidSurfaces(grid, boundary_height, top_height)`. Oil (800, material 1) over water (1000, material 0), closed
box 0.4 x 0.4 x 0.8, w 0.05, and the two-level grid. Unit: `LiquidsApart_IsEmpty`,
`FieldsOfOtherGridVersion_IsWrongGridVersion`, `StaleGeometry_IsWrongStageOrder`; functional:
`FlatBoundary_LowShareExact` (z 0.2375: 0.25, 1e-12, curvature 0), `OilDrop_CurvatureTwoOverRadius` (R 8 w: 2 %,
positive where the low cell is oil), `CrossedPieces_ReturnedInFaceOrder`. Rejects: the curvature sign not flipped when
the low cell is water.
- [ ] Commit: `Find the boundary between two liquids that do not mix`.
### Task 29: `FindMaterialBoundaries` on the GPU
**Kind:** device. **Review:** Opus: is the compaction in ascending piece order? **Needs:** Task 28, Task 27.
**Touches:** `material_boundary_cpu.cc`, device files of `material_boundary`. **Brief:** One thread per piece; crossed
pieces compacted by `BuildGroupsByDestination`. Device files on Task 28's flat boundary and oil drop.
- [ ] Commit: `Find the boundary between two liquids on the GPU`.
### Task 30: `FindAirPockets` on the CPU
**Kind:** numerics. **Review:** Opus: do labels give the smallest index for any schedule; trace a split bubble's gas
shares. **Needs:** Task 10, Task 24. **Touches:** `air_pockets.h`, `air_pockets_cpu.cc`, `label_propagation.h`,
`air_pockets.test.cc`, `label_propagation.test.cc`. **Brief:** Design 3 `air_pockets.h`, 5 steps 9 to 12; port
`liquid_air_components.cc:36-122, 124-201`, `liquid_cavity.cc:45-80, 153-304`. Shared `ApplySmallestLabel`,
`ApplyPointerJump`. Plan decisions: the domain top is marked in `grid_edge_is_open_to_sky`; overlap uses the new
`air_volume` of matching cells; tracked gas stored at atmosphere pressure; a new enclosed resolved pocket takes
`next_blob_id++`; `kStepTooLongForAirPocket` above the new limit. Unit, 8^3 of 0.05 m: row "Air pocket classes"
(`ClosedBubble_IsEnclosed` 3^3, `BubbleUnderOpenTop_IsVented`, `BubbleBesideMissingBlock_IsUnknownFrontier`,
`SplitBubble_LargerPartKeepsBlobId`), `TrackedGasReachesFrontier_IsAirPocketFateUnknown`,
`TrackedGasCells_BelongToNoPocket`, `SmallPocket_IsNotResolvedAndAtAtmosphere`, `MorePocketsThanStorage_IsBadInput`,
`StaleGeometry_IsWrongStageOrder`, `PrivateForm_LabelPastTheGrid_IsInternalFault`, `ApplySmallestLabel,
AnySchedule_GivesSmallestIndexOfEachSet`. Rejects: labels in breadth-first visiting order.
- [ ] Commit: `Find air pockets and what became of their gas`.
### Task 31: `FindAirPockets` on the GPU
**Kind:** device. **Review:** Opus: does propagation stop on a pass that changes nothing? **Needs:** Task 30, Task 27.
**Touches:** `air_pockets_cpu.cc`, `air_pockets_steps.h`, device files of `air_pockets`. **Brief:** Design 6: passes
with a device flag; overlaps by `BuildStableOrder` on `(old << 32) | new`, one thread per pair; the list copied to
`pocket_storage` for the history. Device files on Task 30's scenes.
- [ ] Commit: `Find air pockets on the GPU`.
### Task 32: Equations on the CPU: indexes and connections
**Kind:** numerics. **Review:** Opus: trace each air end's reference. **Needs:** Task 11, Task 15, Task 28, Task 30.
**Touches:** `pressure_equations.h`, `pressure_equations_cpu.cc`, `pressure_equations_steps.h`,
`pressure_equations.test.cc`, `testing/pressure_scenes.{h,cc}`. **Brief:** Design 3 `pressure_equations.h` (CPU only),
`ComputeEquationIndexes`, 5 step 13; port `mac_pressure_3d_system.cc:279-473`. Scenes gain `EquationSceneArrays`
(`.inputs(grid, snapshot)`) and `BuildHydrostaticColumn`. Unit: Review Focus 4 (gas 300 Pa, enclosed resolved pocket
200, vented pocket, grid edge: 300, 200, 0, 0, each plus sigma curvature),
`MaterialBoundaryEntry_SetsJumpAndSeriesDensity` (0.3, 0.03, 2: jump -0.06),
`CellWithoutParticles_TakesNeighbourDensity`, `NonFiniteDensity_IsBadInput`, `ConnectionsOrderedByFacePiece`,
`PrivateForm_ConnectionEndPastTheGrid_IsInternalFault`; row `ComputeEquationIndexes, MatchesBuild` (Task 33's scene and
a `kGas` copy). Rejects: pocket before gas.
- [ ] Commit: `Connect the liquid cells of the pressure equations`.
### Task 33: Equations on the CPU: cell rows and free solids
**Kind:** numerics. **Review:** Opus: is the term order the design's; trace one push through `G`. **Needs:** Task 32,
Task 10. **Touches:** `pressure_equations_cpu.cc`, `pressure_equations_steps.h`, `pressure_equations.test.cc`,
`tests/pressure/equations_symmetric_and_positive.test.cc`. **Brief:** Design 5 steps 14, 15 (unguided `G` from Task 12,
once per build, 288 B per solid); port `mac_pressure_3d_arithmetic.h:263-313`. Unit: row "Pressure law"
`InfiniteStiffness_SameFieldsAsCannotBeSqueezed`, `BulkStiffnessNotPositive_IsPressureLawOutOfRange`,
`FreeSolidsMismatch_IsBadInput` (index past the list, mass 0, motion before pressure of size 5); functional design row
`SymmetricAndPositive` (two-level, slanted solid, a free solid with 3 hand pushes, 20 random pairs, 1e-12). Rejects: the
free-solid term without the inertia.
- [ ] Commit: `Build the pressure equation of every liquid cell`.
### Task 34: Blobs, the sealed-blob check and added volume rates
**Kind:** numerics. **Review:** Opus: are blob totals per-group partials; trace the sealed check's magnitude. **Needs:**
Task 33. **Touches:** `pressure_equations.h`, `pressure_equations_cpu.cc`, `pressure_equations_steps.h`,
`pressure_equations.blobs.test.cc`. **Brief:** Design 3 `ApplyAddedVolumeRate`, `ComputeBlobOfCell`, 5 step 16; port
`mac_pressure_3d_arithmetic.h:326-399` without the pin; labels by `label_propagation.h`, joined through connections and
a shared free solid. Unit, full box 4^3 of 0.1 m: rows `SealedBlobOneSidePushedIn_IsVolumeMismatch` (U 0.1: 0.016, limit
`2e-5 * 0.064`), `SealedBlobCheck, WhenRatesApplied` (rates -0.016 pass, zero fail), `ComputeBlobOfCell,
TwoBodiesOfWaterAndAChamber`, "Errors" `TwoBadCells_LowerCellReported` (NaN carried in cells 70 and 5: cell 5; the
earlier equations then give `kWrongStageOrder`); `BlobClasses`. Rejects: a blob total by one running sum.
- [ ] Commit: `Report the volume a sealed blob cannot absorb`.
### Task 35: The equations on the GPU
**Kind:** device. **Review:** Opus: is the equation index a prefix sum over per-block counts? **Needs:** Task 34,
Task 31. **Touches:** `pressure_equations_cpu.cc`, `pressure_equations_steps.h`, device files of `pressure_equations`.
**Brief:** Design 6: `ComputeExclusivePrefixSum`, `BuildGroupsByDestination` (`order_buffers`), labels by propagation,
blob partials by `block_sum_steps.h`. Device files on Tasks 32 to 34 scenes, also for `ApplyAddedVolumeRate` and
`ComputeBlobOfCell`.
- [ ] Commit: `Build the pressure equations on the GPU`.
### Task 36: Volume correction rate on the CPU and the GPU
**Kind:** device. **Review:** Opus: does each bisection sum by the per-group rule? **Needs:** Task 35. **Touches:**
`volume_correction.h`, `volume_correction_cpu.cc`, `volume_correction_steps.h`, `volume_correction.test.cc`, the device
files of `volume_correction`. **Brief:** Design 3 `ComputeVolumeCorrectionRate`, 5 step 17; port
`liquid_eos_sensor_3d.cc:437-456, 458-569`. Plan decision: sealed blobs from the snapshot alone. Unit:
`OneCell_IsLogRatioOverDuration` (target 1, sensed 1.01, 0.5 s: `filled_volume (-ln 1.01 / 0.5)` added; clamped),
`SealedBlob_SumsToZero` (`1e-12 sum |rate|`), `StaleGeometry_IsWrongStageOrder`; device files. Rejects: the shift found
without the clamp.
- [ ] Commit: `Add the volume correction rate`.
### Task 37: Carried pressure on the CPU and the GPU
**Kind:** device. **Review:** Opus: is the back point's value linear between 8 centres? **Needs:** Task 18. **Touches:**
`carried_pressure.h`, `carried_pressure_cpu.cc`, `carried_pressure_steps.h`, `carried_pressure.test.cc`, the device
files of `carried_pressure`. **Brief:** Design 3 `ComputeCarriedPressure`; port
`main:native/src/liquid_substep_3d_staging.cc` near line 77. Plan decision: centre velocity the mean of two faces per
axis (pieces by area), back point `centre - dt u`, trilinear on the 8 same-size centres. Unit:
`ZeroVelocity_IsCommitted`, `UniformVelocityLinearPressure_IsExact` (`3 x + 2 z`, u (0.1, 0, 0), dt 0.5: `p(x - 0.05)`,
1e-12), `NoCommittedValue_KeepsOwnOrFallback`; device files. Rejects: the forward point.
- [ ] Commit: `Carry the committed pressure along the flow`.
### Task 38: The pieces of the solve on the CPU
**Kind:** numerics. **Review:** Opus: is each `GivenTerms` form the design's comment? **Needs:** Task 34. **Touches:**
`flow_imbalance.h`, `coupled_solve_pieces.h`, `solve_pieces_cpu.cc`, `solve_pieces_steps.h`, `flow_imbalance.test.cc`,
`coupled_solve_pieces.test.cc`. **Brief:** Design 3 the forms without a blob buffer of `ComputeFaceInertia`,
`ComputePressurePush`, `ApplyPressure`, `ComputeFlowImbalance`, `GivenTerms`, `ComputeVolumeError`, `ComputeOwnWeight`,
`ComputeStartPressure`, `ComputeWasSolved`. Unit: row `ComputeFlowImbalance, OneFaceInflow_IsPositive` (1e-15);
`IsAreaDistanceDensity`, `LeftOut_IgnoresReferenceAndJump`, `EqualsPushOverInertia`, `LeftOut_IsOpenFlowMinusSqueeze`,
`NullScale_EqualsCellEquationOwnWeight`, `CarriedInEquationCellsZeroElsewhere`, `MarksConnectedPiecesAndEquationCells`
(every place written), `StaleEquations_IsWrongStageOrder`. Rejects: `kLeftOut` keeping reference pressures.
- [ ] Commit: `Expose the pressure pieces the joint solve reuses`.
### Task 39: The check, the zero mean and the offset on the CPU
**Kind:** numerics. **Review:** Opus: does the check read only the velocity? **Needs:** Task 38. **Touches:**
`pressure_solve.h`, `flow_imbalance.h`, `coupled_solve_pieces.h`, `solve_pieces_cpu.cc`, `solve_pieces_steps.h`,
`flow_imbalance.check.test.cc`, `coupled_solve_pieces.test.cc`. **Brief:** Design 3 `SolveSettings`,
`FlowImbalanceReport` (this task creates `pressure_solve.h` with these two), `CheckFlowImbalance`,
`ApplyZeroMeanToSealedBlobs`, `ApplyPressureOffset`; 5 steps 16, 21. Unit: row "Check is independent"
`WrongPressure_ReportsHandComputedError` (Task 44's two-cell fixture, p (1.7, 1.4), every field by hand, 1e-12),
`JumpPresent_AddsNormLimit`, `VolumeWeightedMeanIsZero`, `SealedMeanEqualsCarriedMean`. Rejects: a report from the
solver's running error.
- [ ] Commit: `Add the one stop rule of every pressure solve`.
### Task 40: The pieces on the GPU
**Kind:** device. **Review:** Opus: are totals through `ComputeTotalOfBlocks`? **Needs:** Task 39, Task 35. **Touches:**
`solve_pieces_cpu.cc`, `solve_pieces_steps.h`, device files of `solve_pieces`. **Brief:** Per-face and per-cell
functions over `cell_equation_math.h`. Device files on Task 33's scene for every function of Tasks 38 and 39.
- [ ] Commit: `Run the pressure pieces on the GPU`.
### Task 41: The ladder's rungs on the CPU
**Kind:** numerics. **Review:** Opus: trace a merge at negative coordinates; are rung 1's members in one block?
**Needs:** Task 34. **Touches:** `pressure_ladder.h`, `pressure_ladder_cpu.cc`, `pressure_ladder_steps.h`,
`pressure_ladder.test.cc`, `tests/pressure/ladder_on_random_grids.test.cc`. **Brief:** Design 3 `BuildPressureLadder`, 5
step 18 (layout, both modes); port `mac_pressure_3d_multigrid.cc:102-165` with the size-level rule. Plan decisions: rung
0 weights `flow_per_pressure connection_scale`, free solids out; key passes on merged `CellId.value` then `blob_index`;
smallest level's siblings first, level 0 by `cell_coord / 2` with a floor; terminal at 32 or fewer; rung 1 per block
(`ComputeExclusivePrefixSum`), rungs 2+ by two `BuildStableOrder` passes; room by ascending first cell. Unit: design row
"Ladder" `CoarseEqualsMergeOfFineOfSpread` (two-level, two blobs, 1e-12), Review Focus 2 (origin (-0.8, -0.8, -0.8),
coords -3..2), `MergeNeverCrossesABlob`, `SmallestLevelMergesFirst`, `StaleEquations_IsWrongStageOrder`, design rows
`BlobOfTwentyEquations_...`, `DirectSolveRoomFull_...` (three 10-cell drops, room 250); functional design row
`FirstRungMembersShareOneBlock` (the first 100 of `BuildShuffledRandomGrids()`, two blobs each, against a test-side
sort). Rejects: truncating `/ 2`.
- [ ] Commit: `Build the pressure ladder by size level`.
### Task 42: One pass down and up the ladder on the CPU
**Kind:** numerics. **Review:** Opus: is the sealed total removed first and the mean last? **Needs:** Task 41.
**Touches:** `pressure_ladder.h`, `pressure_ladder_cpu.cc`, `pressure_ladder_steps.h`, `pressure_ladder.pass.test.cc`,
`tests/pressure/ladder_preconditioner.test.cc`. **Brief:** Design 3 `ApplyPressureLadder`, 5 step 18; port
`mac_pressure_3d_multigrid.cc:167-214`, `mac_pressure_workspace_3d.cc:299-398`, all `double`. Plan decision: zero guess,
Jacobi down, gather, Cholesky of each terminal blob with its first coarse cell grounded, spread, Jacobi up; beyond the
room a Jacobi pass each way; one-to-one blobs not smoothed at rung 0. Tests: unit
`ScaleOne_EqualsLadderSolvePressureBuilds`, `ThirtyTwoCellBlob_IsSolvedExactly` (1e-12); functional row "Ladder as
preconditioner" (scale in `[0.1, 1]`, 1e-12). Rejects: the mean removed without the input total.
- [ ] Commit: `Add one pass down and up the pressure ladder`.
### Task 43: The ladder on the GPU
**Kind:** device. **Review:** Opus: is each coarse cell one thread over fixed members; how large is the direct-solve
frame? **Needs:** Task 42, Task 40. **Touches:** `pressure_ladder_cpu.cc`, `pressure_ladder_steps.h`, the device files
of `pressure_ladder`. **Brief:** Rungs built on the device (sort with `order_buffers`), one thread per terminal blob,
none on the CPU. Device files on Task 41's two-level case for both functions.
- [ ] Commit: `Build and apply the pressure ladder on the GPU`.
### Task 44: `SolvePressure` on the CPU
**Kind:** numerics. **Review:** Opus: trace one iteration's `rz`, `dq` and the sealed correction; is the progress read
before the first iteration? **Needs:** Task 39, Task 42. **Touches:** `pressure_solve.h`, `pressure_solve_cpu.cc`,
`pressure_solve_steps.h`, `pressure_solve.test.cc`, `tests/pressure/pressure_solve_cases.test.cc`. **Brief:** Design 3
`SolvedArrays`, `SolveResult`, `SolvePressure` (mark 0 first, the equations' try on success), 5 steps 19 to 21; port
`mac_pressure_workspace_3d.cc:462-659`, `mac_pressure_3d_multigrid.cc:341-357`. Unit, row "Two cells" from
`main:docs/adaptivity/native-pressure-boundaries.md`, `adaptive-pressure-graph-inputs.md`,
`native/tests/test_mac_pressure_3d_system.cc:52-120, 255-360`: `TwoCellsExteriorPressureAndSolidFlow`
(`BuildTwoLevelGrid` 2 x 1 x 1 big cells of 1 m, the second split; L (V 1), S at small (2, 0, 0) (V 0.125); L-S open
0.25, density 1, distance 0.75; S low-Y edge 0.25, open 0.125, distance 0.25, rate +0.0625, reference 1 Pa; L low-X open
0, rate +0.125; dt 1: p (1.75, 1.375), +0.5, -1.5; 1e-9), `TwoCellsAddedRateAndBlockedInteriorPiece` (open 0.125, rate
+0.0625, L added 0.09375, S edge open 0.25: (1.28125, 1.09375), +0.25, -0.375); row `CancelSet_ReturnsCancelled`;
`ZeroIterationsAllowed_IsNotConverged`, `OutputsOfOtherGridVersion_IsWrongGridVersion`. Functional: design row
`LinearPressureInSealedCube` (`[-1, 1]^3`, w 0.25 and two-level 0.5 below x 0.5, dt 0.5, density 2, X pieces 0.1875:
2e-5 1/s, 1e-4 Pa), Review Focus 1 (1e5 Pa), row `FreeSolidRankOne_DqEqualsDirectProduct` (Task 33's scene, 10 random d,
1e-12). Rejects: no restart from the true error.
- [ ] Commit: `Solve for the pressure of scenes without viscosity`.
### Task 45: `SolvePressure` on the GPU
**Kind:** device. **Review:** Opus: do `rz`, `dq` and step sizes stay on the device? **Needs:** Task 44, Task 43.
**Touches:** `pressure_solve_cpu.cc`, `pressure_solve_steps.h`, device files of `pressure_solve`. **Brief:** Design 6:
the progress record (iteration, finished flag, `PressureFailure`, `rz`, `dq`) read every 8 iterations; every function
returns on the finished flag. Device files on Task 44's cases (solve bounds); `gpu` adds `OnGpuCancel_ReturnsCancelled`.
- [ ] Commit: `Solve for the pressure on the GPU`.
### Task 46: Validity marks and stale inputs across the stages
**Kind:** integration. **Review:** Opus: which reader reports what for mark 0, another try, another build? **Needs:**
Task 44, Task 36. **Touches:** `tests/pressure/validity_marks_across_stages.test.cc`. **Brief:** Rulings 2, 18, 20;
functional, `BuildBoxGrid` 8^3: rows `FindLiquidSurface, FailedCall_LaterReadersAreWrongStageOrder` (a success, then
`kCellSplitBySolid`; the old snapshot to `FindAirPockets`, `BuildPressureEquations`, `ComputeEquationIndexes`,
`FindMaterialBoundaries`, `ComputeVolumeCorrectionRate`; a snapshot of try 0; a failed liquid-field
`ComputeDistanceToSurface`) and `SolvePressure, FailedSolve_MarkIsZero` (`max_iterations` 1, then a success);
`StaleEquations_EveryPieceIsWrongStageOrder`, `OtherGridVersion_IsWrongGridVersion`. They pass on arrival; a failure is
a finding for the owning task. Rejects: `kWrongGridVersion` after a failed build.
- [ ] Commit: `Test the validity marks across the pressure stages`.
### Task 47: The GPU stack estimate
**Kind:** device. **Review:** Opus: is the entry the largest frame of every pressure GPU function? **Needs:** Task 45,
Task 37, Task 14. **Touches:** `pressure_memory_estimate.{h,cc}`, `pressure_buffers_cpu.cc`,
`pressure_memory_estimate.test.cc`, `pressure_memory_estimate.no_gpu.test.cc`,
`tests/pressure/pressure_stack_on_gpu.test.cc`. **Brief:** Design 3 `BuildPressureStackEstimate`; finding 3.3. One
`kDriverStack` entry, `bytes_each` the largest `k<Op>StackBytes`, nothing for `kCpu`; `BuildPressureBuffers` reserves it
(as `ReserveParticlesToGridStackOnGpu`). Tests: `OnCpu_CountsNothing`; `no_gpu` `OnGpuWithoutAGpu_IsRunOnCallFailed`;
`gpu` `EveryFunctionFrame_AtMostTheEntry`. Task 81 raises it for the batched functions.
- [ ] Commit: `Count the GPU stack of the pressure functions`.
### Task 48: Scenes: hydrostatic column, driven solid, static drop
**Kind:** integration. **Review:** Opus: is each expectation the design's with its bound; why does the known-open test
fail? **Needs:** Task 44, Task 30, Task 25. **Touches:** `tests/pressure/pressure_scenes_one_piece.test.cc`,
`docs/known-open-physics.md` (new). **Brief:** Chain `FindLiquidSurface` (Task 22 fields) -> `FindAirPockets` ->
`BuildPressureEquations` -> `SolvePressure`, box and two-level grids, 1000, 9.81, dt 0.01. Functional: design rows
"Hydrostatic column" (open top 0.4 x 0.4, w 0.1, two-level big 0.2 below z 0.4, H 0.43 or 0.53, Z pieces at `-g dt`),
`SolvePressure, WritesStepArrays`, "Driven solid, swept volume" (domain box 0.8 x 0.4, w 0.1, H 0.27, plane x 0.05 at
+0.1 m/s), "Static drop" (R 8 w, 16 w, w 1 mm, sigma 0.0728, dt 5e-4; at 16 w about 46,000 cells, one solve). Known-open
`DrivenSolidReceivingVolume_KnownOpen` (outflow `U * 0.27 * 0.4`) and its line in `docs/known-open-physics.md` (created
here, one-line header).
- [ ] Commit: `Test the pressure module on whole liquid scenes`.
### Task 49: Scenes: blobs and a container moved as one
**Kind:** integration. **Review:** Opus: is the chamber's mean the carried mean? **Needs:** Task 48. **Touches:**
`tests/pressure/pressure_scenes_blobs.test.cc`. **Brief:** Functional: rows "Sealed container moved as one" (full box
4^3 of 0.1 m, sides at (0.1, 0, 0): `incompatible_volume_rate` within 1e-12 of `sum |solid_volume_rate|`, X pieces 0.1)
and "Two blobs, one sealed" (open water and a chamber at 500 Pa behind a wall; mirrored in x: same pressure by position,
1e-9).
- [ ] Commit: `Test sealed and open blobs together`.
### Task 50: Scenes: gas beside liquid, and two liquids at rest
**Kind:** integration. **Review:** Opus: does the gas path read the committed array only? **Needs:** Task 48, Task 28.
**Touches:** `tests/pressure/pressure_scenes_gas_and_two_liquids.test.cc`. **Brief:** Functional, hydrostatic column
unless stated: rows `CellContent::kGas, SameAsLiquid`, "Gas pressure at the liquid surface" (200 Pa),
`RisingGasPressureFollowedEachSolve` (100, 150, 225 Pa), "Two liquids at rest" (oil 800 over water 1000, closed box,
both grids, the public path from `ComputeDistanceToSurface` (all, then each material) to `SolvePressure`).
- [ ] Commit: `Test gas beside liquid and two liquids at rest`.
### Task 51: Scenes: two liquids over many steps
**Kind:** integration. **Review:** Opus: does each step rebuild the fields from the moved boundary? **Needs:** Task 50.
**Touches:** `tests/pressure/two_liquids_over_steps.test.cc`. **Brief:** Closed box 0.4 x 0.4 x 0.8, w 0.05 (1,024
cells), oil 800 over water 1000, g 9.81, `mixture_density` by hand per centre; each step `before = previous after - g
dt` on Z pieces, the boundary moved by dt times the mean vertical velocity of its crossed pieces, fields rebuilt.
Functional, dt 0.005: `FlatLayersAtRest_HydrostaticWithJump` (`p_low - p_high = g (1000 * 0.0125 + 800 * 0.0375)`),
`OilDropNoGravity_JumpIsTwoSigmaOverRadius` (0.03, R 8 w, 2 %), `LighterLayerStaysFlatForHundredSteps` (`1e-3 w`;
`max|u| <= 2e-5 w`), `BumpUnderLighterLayer_DoesNotGrow` (`0.2375 + 0.1 w cos(2 pi x / 0.4)`, 100 steps: at most `1.05 *
0.1 w`), `BumpUnderHeavierLayer_Grows` (swapped: above `0.1 w`). Rejects: the jump's sign reversed.
- [ ] Commit: `Test two liquids that do not mix over many steps`.
### Task 52: Repeat runs and the GPU scenes
**Kind:** device. **Review:** Opus: does every `gpu` scene write its digest? **Needs:** Task 51, Task 45, Task 31.
**Touches:** `tests/pressure/pressure_scenes_repeat.test.cc`, `tests/pressure/pressure_scenes_on_gpu.test.cc`.
**Brief:** Functional `cpu`: row "Repeat run" `RepeatRun_SameFields` (Tasks 48 to 51 twice). `gpu`: `OnGpu_MatchesCpu`
(every scene), `OnGpuRepeatRun_SameFields`, `TwoMillionEquations_Converges` (128^3 sealed box, 2,097,152 equations, one
driven side matched by an added rate; prints iterations and ms per iteration).
- [ ] Commit: `Check repeat runs and list the GPU scene runs`.
### Task 53: Coupling formulas and memory entries
**Kind:** numerics. **Review:** Opus: recompute the three hand values. **Needs:** Task 12, Task 17. **Touches:**
`cell_equation_math.h`, `cell_equation_math.test.cc`, `pressure_memory_estimate.cc`, `pressure_memory_estimate.test.cc`,
`pressure_buffers_cpu.cc`. **Brief:** Design 3 `cell_equation_math.h` (A18), C2. Entries: material faces
(`sizeof(BlockingMaterialFace) + 16 + 2 x 12 + 16` each), sealed gas blobs (`sizeof(SealedGasBlob) + 24`), blob of
connection (4 per face place); the order buffers' count the larger of `max_face_pieces` and
`max_blocking_material_faces`. Unit: rows `ComputeMaterialFaceCoefficients, MatchDefinition` (1.6666667e-6,
6.6666667e-4), `ComputeGasSqueezeAllowance, MatchesDefinition` (2.6436e-6), `ComputeMaterialVelocityAfterPressure,
PushesFromHighToLow` (0.666667); `ComputeBufferBytes, CouplingEntries` (10 blocks, 100 faces, 4 blobs),
`CouplingSizesZero_SameBytes`. Rejects: `flow_per_pressure = dt A / m`.
- [ ] Commit: `Add the formulas of blocking materials and sealed gas`.
### Task 54: Blocking-material faces in the equations, the ladder and the pieces
**Kind:** numerics. **Review:** Opus: trace a one-ended face through own weight and right side. **Needs:** Task 53, Task
42, Task 39. **Touches:** `pressure_equations_cpu.cc`, `pressure_equations_steps.h`, `pressure_ladder_cpu.cc`,
`pressure_ladder_steps.h`, `solve_pieces_cpu.cc`, `solve_pieces_steps.h`, `flow_imbalance.h`, `coupled_solve_pieces.h`,
`pressure_equations.material_faces.test.cc`, `pressure_ladder.material_faces.test.cc`, `coupled_solve_pieces.test.cc`.
**Brief:** Design C2 (a), (d), (e), A24 piece comments; port `mixed_contact_3d.cc:432-534`,
`plastic_solid_boundary_3d.cc:406-546` (lumped). Unit: rows `MaterialFaceBetweenTwoCells_WeighsLikeAConnection` (two
cells of 0.1 m, shared piece blocked, A 0.01, m 0.5, dt 0.01: `g = 2e-6`, 1e-15),
`MaterialFaceOneSolvedEnd_IsAReferenceEnd` (a lid of 16), `MaterialFaceAtCoverageVelocity_SameFlowAsWithout` (1e-14),
`MaterialFaceErrors_AreBadInput`, `MaterialFacesInRungZero`, ladder `SymmetricAndPositiveWithMaterialFaces`,
`MaterialFacesAccepted_MatchHandValues` (+2e-6 whatever the scale; `kLeftOut` p (1, 0): -2e-6, +2e-6). Rejects: `g_k`
times `connection_scale`.
- [ ] Commit: `Put the inertia of blocking materials in the pressure equations`.
### Task 55: Sealed gas blobs in the equations, the ladder and the pieces
**Kind:** numerics. **Review:** Opus: trace one blob's elimination into a cell's operator and right side. **Needs:**
Task 54. **Touches:** `pressure_equations_cpu.cc`, `pressure_equations_steps.h`, `pressure_ladder_cpu.cc`,
`solve_pieces_cpu.cc`, `pressure_equations.sealed_gas.test.cc`, `coupled_solve_pieces.test.cc`,
`tests/pressure/equations_symmetric_and_positive.test.cc`. **Brief:** Design C2 (b) to (e). Unit: Review Focus 4
`AirEndPrecedence_SealedBlobFirst` (gas 300 Pa in the blob: `sigma curvature + 7` Pa), design rows
`SealedBlobElimination_EqualsSchurProduct` (column 2 x 2 x 6 of 0.05 m, four gas cells, 20 random x, 1e-13),
`LiquidUnderSealedBlob_IsCanBeSqueezed`, `TwoBodiesOfWaterUnderOneBlob_AreOneLiquidBlob`,
`SealedBlobErrors_AreBadInput`, `SealedBlobConnectionsAreReferenceEnds`, `BlobFormsWithoutBlobBuffer_IsBadInput`;
functional: rows `SymmetricAndPositiveWithMaterialFaces`, `...WithSealedBlob` (Task 33's scene plus two two-ended faces,
four one-ended, then the blob, then both; 1e-12). Rejects: the blob's `g_c` counted twice.
- [ ] Commit: `Solve sealed gas blobs with the liquid pressure`.
### Task 56: `SolvePressure` and the check with both couplings
**Kind:** numerics. **Review:** Opus: recompute 3333.33 Pa and 2/3 m/s; are the outputs written only after the check?
**Needs:** Task 55, Task 44. **Touches:** `pressure_solve_cpu.cc`, `pressure_solve_steps.h`, `solve_pieces_cpu.cc`,
`flow_imbalance.h`, `pressure_solve.coupled.test.cc`. **Brief:** Design 3 A18 parts of `SolvedArrays`,
`FlowImbalanceReport`, `CheckFlowImbalance`; C2 recovery; step 19 (`G_j`, `h_j`, `dq -= sum G_j h_j`). Unit: design rows
`LiquidCellUnderMaterialFace_ShareMomentum` (0.1 m, 1000, low Z to air open 0.01, distance 0.1, u 1; lid A 0.01, m 0.5,
u* 0; dt 0.01; M 1 kg: 3333.33 Pa, 2/3 m/s, 1e-9), `LiquidCellUnderSealedGas_SpringStep` (width 1, rho 1, dt 1, area 1,
distance 0.5, u 1; V 1.4, p0 1 (S 1): 0.25, 0.5, 0.5 m/s), `MaterialFlowFromPressure` (p 3000), `SealedBlobRowChecked`
(p 0.3), `CouplingAbsent_SameFieldsAsBefore`, `CouplingSpansWrongSize_IsBadInput`. Rejects: material velocity from the
solver's vectors.
- [ ] Commit: `Correct material faces and sealed gas in the pressure solve`.
### Task 57: Pieces with given sealed gas pressures (A24)
**Kind:** numerics. **Review:** Opus: recompute each hand value of the spring fixture. **Needs:** Task 56. **Touches:**
`coupled_solve_pieces.h`, `flow_imbalance.h`, `solve_pieces_cpu.cc`, `solve_pieces_steps.h`,
`coupled_solve_pieces.sealed_gas.test.cc`. **Brief:** Design 3 the blob-buffer forms and
`ComputeBlockingMaterialVelocities`. Task 56's spring fixture (`g = 2`, velocity per pressure 2, inertia 0.5, S 1, c 0).
Unit: rows `SealedGasRowFromGivenPressure` (q 0.5: 0; 0.6: -0.1), `SealedGasFarEndFromGivenPressure` (-0.25 N s; 0.5
m/s), `SealedGasOwnWeight` (2; null 3), `SealedGasStartIsCarried` (0.3), `ComputeBlockingMaterialVelocities,
MatchesFormula` (0.6 m/s; wrong size `kBadInput`), `GivenBlobPressureChecked` (1e-5 1/s; q 0.6 `kNotConverged`; size 0
`kBadInput`). Rejects: the far end without `ref_c` under `kIncluded`.
- [ ] Commit: `Let the pieces carry sealed gas pressures`.
### Task 58: Pieces with given material and free-solid velocities (A26, A27)
**Kind:** numerics. **Review:** Opus: is the free-solid sign the one giving `+dt push^T G push`? **Needs:** Task 57.
**Touches:** `coupled_solve_pieces.h`, `pressure_equations.h`, `pressure_equations_cpu.cc`, `solve_pieces_cpu.cc`,
`solve_pieces_steps.h`, `coupled_solve_pieces.coupled_velocities.test.cc`. **Brief:** Design 3 `CoupledVelocities`, its
forms, `ComputeCoupledPush`, the `material_face_scale` form, `free_solid_motion_before_pressure`; one per-cell helper
chooses a given `w_k` or Task 54's elimination. Unit: rows `GivenMaterialVelocity` (w 0.3: -0.003, +0.003),
`GivenFreeSolidMotion` (Task 33's solid, seeded xi), `MaterialAndFreeSolid` (1e-4, -1e-4, 0.3 N s), `MaterialFaceScale`
(1e-6; null 2e-6), `CoupledVelocitiesChecked` (6.6667e-4; `w + 1e-3` `kNotConverged`), `ShortBuffers_AreBadInput`.
Rejects: the `g` term added to a given `w`.
- [ ] Commit: `Let the pieces take given material and solid velocities`.
### Task 59: The coupling on the GPU: equations, ladder and solve
**Kind:** device. **Review:** Opus: are blob sums per-group with one thread per cell gathering? **Needs:** Task 56,
Task 45. **Touches:** `pressure_equations_gpu.{h,cu}`, `pressure_ladder_gpu.cu`, `pressure_solve_gpu.{h,cu}`,
`tests/pressure/coupled_solve_steps_in_every_thread_order.test.cc`, `tests/pressure/coupled_solve_on_gpu.test.cc`.
**Brief:** Lists by `BuildGroupsByDestination`. Every-thread replay and `gpu` on Tasks 54 to 56 scenes (equations,
ladder, solve; velocity and pressure bounds; twice `_SameFields`); `no_gpu` `CoupledOnGpuWithoutAGpu_IsRunOnCallFailed`.
- [ ] Commit: `Solve blocking materials and sealed gas on the GPU`.
### Task 60: The coupling on the GPU: the pieces
**Kind:** device. **Review:** Opus: is each free solid's push sum per-group with no atomics? **Needs:** Task 58,
Task 59. **Touches:** `solve_pieces_gpu.{h,cu}`, `tests/pressure/coupled_pieces_steps_in_every_thread_order.test.cc`,
`tests/pressure/coupled_pieces_on_gpu.test.cc`. **Brief:** Material and free-solid buffers whole on the GPU. `gpu`: rows
`CoupledSolvePieces, OnGpu_EqualsCpu` (Task 55's column with Task 54's faces) and `CoupledVelocityPieces,
OnGpu_EqualsCpu` (Task 58's values).
- [ ] Commit: `Run the coupled pressure pieces on the GPU`.
### Task 61: Scenes: a snow layer under water, and a floating one
**Kind:** integration. **Review:** Opus: recompute `x*` and `omega`; does the lagged reference grow as stated?
**Needs:** Task 56. **Touches:** `testing/pressure_scenes.{h,cc}`, `tests/pressure/snow_layer_scenes.test.cc`.
**Brief:** Design "Coupling scene tests" rows with their setups; scenes gain `BuildBlockingMaterialFacesForTest(grid,
snapshot, face_mass, velocity)`. Functional: `WaterOnSnowLayer_InterfaceHoldsAndCarriesTheWeight` (4 x 4 x 8 of 0.05,
500 steps), `LightSnowLayer_StableWhereLagGrows`, `FloatingSnowLayer_FloatsAtDisplacedDepth` (16 x 2 x 12 of 0.025, 300
steps), `FloatingSnowLayer_OscillationDoesNotGrowWhereLagGrows` (500 steps); lagged references test-only. At most 384
cells.
- [ ] Commit: `Test liquid resting on and floating a light material`.
### Task 62: Scenes: a sealed gas pocket solved with the liquid
**Kind:** integration. **Review:** Opus: recompute `k`, `omega` and `1 / sqrt(1.01)`. **Needs:** Task 56. **Touches:**
`tests/pressure/sealed_gas_scenes.test.cc`. **Brief:** Design rows with setups:
`SealedGasAboveColumn_PeriodIsSpringPeriod` (3,142 steps of 64 cells), `SealedGasAboveColumn_StableWhereLagGrows` (79
steps), `SealedGasHeatedAboveStillWater_RisesInTheSameSolve` (6.5625 Pa). Between steps the loop does gas's part only:
`V -= dt` inflow, `p0 = atmosphere + sealed_gas_pressure`, carried.
- [ ] Commit: `Test a sealed gas pocket solved with the liquid`.
### Task 63: The exact reference
**Kind:** numerics. **Review:** Opus: is the reference independent of the C++ (dense, exact, the blob a true unknown)?
**Needs:** Task 56. **Touches:** `reference/pressure/dense_cell_equations{,_test}.py`,
`tests/pressure/data/dense_cell_equations_cases.txt`, `tests/pressure/dense_reference.test.cc`. **Brief:** Design 7
"Python reference" (Ruling 3). Standard library; doubles read as `fractions.Fraction`; exact elimination; the step 16
mean after; rounded once. Four cases of tens of cells, each with a size step, partly filled cells, a jump, squeeze
allowance, a driven solid and a sealed blob; the fourth also two two-ended and three one-ended material faces and a
sealed gas blob on four cells (an extra unknown). One line per case, `float.hex`, read through
`FLUIDITY_DENSE_CELL_EQUATIONS_CASES_PATH`. Tests: Python `test_cases_file_is_current`,
`test_solution_satisfies_every_equation`; functional row `DenseReference, FourCases_MatchStoredAnswers` (1e-8). Rejects:
a sealed blob by least norm without the mean rule.
- [ ] Commit: `Check the pressure solve against an exact reference`.
### Task 64: The Lean proof
**Kind:** numerics. **Review:** Opus: do the theorems state design 7's three claims with material faces in the model?
**Needs:** Task 34. **Touches:** `proofs/Fluidity/PressureEquations.lean`, `proofs/Fluidity.lean`. **Brief:** From
`main:proofs/Fluidity/Pressure.lean`, `PressureTopology.lean`: `pressure_equations_positive_semidefinite`,
`pressure_equations_null_space_is_blob_constants`, `pressure_equations_solvable_iff_blob_sums_vanish`; weighted pairs
and single ends; no pin theorem; the sealed gas elimination not proved. No `sorry`; the gate's `proof` step.
- [ ] Commit: `Prove the pressure equations have only blob constants as free values`.
### Task 65: Comparison with the values `main`'s tests expect
**Kind:** mechanical (comparison only: no separate review). **Needs:** Task 56, Task 25, Task 10. **Touches:**
`testing/pressure_main_comparison_cases.h`, `tests/pressure/pressure_main_comparison.test.cc`. **Brief:** Design 7
"Against the proof of concept"; Ruling 16. Values `main`'s own tests state (`git show main:native/tests/...`), rotated;
the header says where each is written and lists each case with none, with the hand fixture or exact case covering it
(the open-sea wave among them). Functional: `MainComparison, CoefficientsAndSolves_MatchTheValuesMainExpects` (1e-12;
solves at twice the old limit), `PlanarSnowTrial_EqualsOneMaterialFace` if `main`'s snow test states numbers. No case
left: stop BLOCKED with the list.
- [ ] Commit: `Compare pressure formulas with the values main's tests expect`.
### Task 66: Which blocks a batch loads, stated per range
**Kind:** definition. **Review:** Opus: is the reference independent of `FindBorderBlocks`, and complete (bigger blocks,
two stacked widths)? **Needs:** Task 18. **Touches:** `testing/batch_cut_reference.{h,cc}`,
`testing/batch_cut_reference.test.cc`, `tests/pressure/batch_cut_on_random_grids.test.cc`. **Brief:** Design 3
`ApplySolveBatches`, 6 "Block ranges"; finding 6.5. Reference: a range's touching border is every block holding a cell
whose `grid::GeometricGrid` box shares a point with a range cell's box, plus every bigger block, up to level 0, of each
block of the set and of each block read; a stacked width applies it again; the largest `n` by a linear scan of
`grid::BuildRanges`. Functional on the first 100 of `BuildShuffledRandomGrids()`, max loaded `3 *
CountBlocksInLargestLayer`, widths `{kTouchingCells}` and two of them: the checker names "same size level only" and "one
layer for two widths". Task 69 makes the cut pass it.
- [ ] Commit: `State which blocks a solve batch loads`.
### Task 67: Labels joined across batches, stated per cell
**Kind:** definition. **Review:** Opus: is the reference one union-find over the whole grid? **Needs:** Task 66.
**Touches:** `testing/label_join_reference.{h,cc}`, `testing/label_join_reference.test.cc`. **Brief:** Design 3
`JoinLabelsAcrossBatches`, 5 F. Reference: whole-grid labels by union-find (smallest cell place of each set); a
per-batch labeller over a loaded piece and the joins of every border cell. Unit, hand: a chain through five batches, two
bubbles one across a range edge, a set reached only through a stacked border cell; the checker names "joins from range
cells only". Task 73 makes the join pass it.
- [ ] Commit: `State how labels join across solve batches`.
### Task 68: The whole geometry's mark across ranges
**Kind:** definition. **Review:** Opus: is the reference the readers' (arrays equal to a one-piece run of that try)?
**Needs:** Task 24. **Touches:** `testing/snapshot_mark_reference.{h,cc}`, `testing/snapshot_mark_reference.test.cc`.
**Brief:** Ruling 13, design 3 `WriteSnapshotRange`. Reference: the whole buffers are valid for try `t` exactly when
every pass-1 array equals, by field words, `FindLiquidSurface` of try `t` on the whole grid. Unit, `BuildTwoLevelGrid`
of 4 block layers, 2 tries with different particles, 2 ranges, a `kCellSplitBySolid` in each range in turn: the expected
mark per case; the checker names "mark on the first success". Task 72 makes `WriteSnapshotRange` pass it.
- [ ] Commit: `State when the whole liquid geometry is valid`.
### Task 69: `SolveBatches`: build, memory and the cut
**Kind:** integration. **Review:** Opus: do entries equal handed-out bytes; is the cut the largest `n`? **Needs:** Task
66, Task 17. **Touches:** `solve_batches.h`, `solve_batches_cpu.cc`, `solve_batches.test.cc`,
`tests/pressure/batch_cut_on_random_grids.test.cc`. **Brief:** Design 3 `SolveBatches`, `BuildSolveBatches`,
`BuildSolveBatchesMemoryEstimate`, `ApplySolveBatches`. Plan decisions: owns `OrderBuffers` (`max_loaded_blocks`) and
the `GridBuilderBuffers` lent to its loaded `GridBuffers`; entries `pressure: solve batches <what>`: loaded grid
(`BuildGridMemoryEstimate(run_on, 1, max_loaded_blocks)`), border search, two border buffers and the map copy (4 B per
block), border lists (`kCpu`, 8 B per block), staging (`kCpu`, `max_loaded_blocks * 240 * 64`), order buffers. Tests:
unit rows `OneLayerDoesNotFit_IsRunOnCallFailed`, `MatchesAllocatedBytes`, `IntoRunMemory_HandsOutExactlyTheEstimate`
(64 blocks, loaded 16); functional design rows `RangesCoverEveryBlockOnceAndFit`, `LargestRangeIsChosen` (Task 66's
check). Rejects: one layer for two widths.
- [ ] Commit: `Cut a grid into batches for a solve that does not fit`.
### Task 70: `SolveBatches`: loading and copies
**Kind:** integration. **Review:** Opus: is the range written back as one slice, copies counted by direction? **Needs:**
Task 69. **Touches:** `solve_batches.h`, `solve_batches_cpu.cc`, `solve_batches_steps.h`,
`solve_batches.copies.test.cc`. **Brief:** Design 3 `LoadSolveBatch`, the four copy templates, `SolveCopyReport` and its
two functions, the details paragraph (instantiations, `sizeof <= 64`). Unit, `BuildTallBoxGrid(0.1, {8, 8, 64})`: design
rows `LoadedBlocksEqualWholeBlocksThroughTheMap`, `WritesRangeBlocksOnly`, `ItemsOfLoadedBlocksInPieceOrder` (0 to 5
items), `WholeTooShort_IsBadInput`, `CancelSet_IsCancelledAndLoadsNothing`, `CountsLoadsSweepsAndBytes` (two sweeps of 4
batches: 8 loads). Rejects: border blocks written back.
- [ ] Commit: `Load solve batches and copy their values`.
### Task 71: The batched layout of the buffers
**Kind:** integration. **Review:** Opus: is each entry's `where` the design's? **Needs:** Task 70, Task 53. **Touches:**
`pressure_buffers.h`, `pressure_buffers_cpu.cc`, `pressure_memory_estimate.cc`, `pressure_buffers_access.h`,
`pressure_buffers.test.cc`, `pressure_memory_estimate.test.cc`. **Brief:** Design 3 `max_loaded_blocks`,
`FindSolveBatches`, `ReadSolveCopyReport`, the batched estimate; 5 F. Pass-1 arrays, rungs 1+, factors (`4 max_cells`)
and per-block or given entries `kRunOn`; other per-place entries `kCpu` (`kLockedForCopies`) and again `kRunOn` at
`max_loaded_blocks`; order buffers the largest of `max_loaded_blocks * 240`, `max_cells`, `max_blocking_material_faces`.
Plan decision: `void ResetSolveCopyReport(PressureBuffers&)`. Unit: row `BatchedLayout_EntriesSplitByWhere` (64, loaded
16), the batched case of `IntoRunMemory_...` (loaded 4), `LoadedBlocksAboveMaxBlocks_IsBadInput`,
`BatchedBuffers_ReportZeroAfterReset`, `OnePieceBuffers_DoesNothing`.
- [ ] Commit: `Keep the pressure working buffers in CPU memory for batches`.
### Task 72: `WriteSnapshotRange`
**Kind:** numerics. **Review:** Opus: whole mark 0 first, the piece's on success (Ruling 13); scalars the largest?
**Needs:** Task 68, Task 71. **Touches:** `pressure_buffers.h`, `snapshot_range_cpu.cc`,
`pressure_buffers.snapshot_range.test.cc`, `tests/pressure/snapshot_range_pieces.test.cc`. **Brief:** Design 3
`WriteSnapshotRange`; A30 assertion. Unit: `PieceOfAnotherGrid_IsWrongGridVersion`, `PieceMarkZero_IsWrongStageOrder`;
functional row `PiecesGiveTheWholeGrid_SameFields` (`BuildTwoLevelGrid` 8 layers, analytic surface, slanted solid,
ranges of 2 layers) and Task 68's cases.
- [ ] Commit: `Copy a range's liquid geometry into the whole buffers`.
### Task 73: `JoinLabelsAcrossBatches`
**Kind:** numerics. **Review:** Opus: does the smallest label win through any chain? **Needs:** Task 67, Task 70.
**Touches:** `solve_batches.h`, `label_join_cpu.cc`, `solve_batches.label_join.test.cc`. **Brief:** Design 3
`LabelJoin`, `JoinLabelsAcrossBatches`. Unit: rows `ChainThroughFiveBatches_SmallestLabelWins`,
`NoJoins_EveryLabelItsOwn`; Task 67's cases. Rejects: one pass of joins in list order.
- [ ] Commit: `Join labels across solve batches`.
### Task 74: Air pockets and material boundaries in batches
**Kind:** numerics. **Review:** Opus: are pocket volumes per-group and the list written once? **Needs:** Task 72, Task
73, Task 30, Task 28. **Touches:** `air_pockets_cpu.cc`, `material_boundary_cpu.cc`,
`tests/pressure/pockets_and_boundaries_in_batches.test.cc`. **Brief:** Design 5 F. Functional, one piece and loaded 3
and 5 times `CountBlocksInLargestLayer`: rows `FindAirPockets, InBatches_...` (domain box 0.8 x 0.8 x 1.6, w 0.05, two
bubbles, one across a boundary, a vented column), `FindMaterialBoundaries, InBatches_SameEntries` (Task 28's oil drop
across a boundary). Rejects: unjoined labels.
- [ ] Commit: `Find air pockets and material boundaries in batches`.
### Task 75: Equations and the volume correction in batches
**Kind:** numerics. **Review:** Opus: are indexes a prefix sum, and 64 bisections 64 sweeps? **Needs:** Task 74, Task
55, Task 36. **Touches:** `pressure_equations_cpu.cc`, `volume_correction_cpu.cc`, `pressure_buffers_access.h`,
`tests/pressure/equations_in_batches.test.cc`. **Brief:** Design 5 F. Functional: rows `BuildPressureEquations,
InBatches_...` (Task 33's scene on 8 layers, its solid in two batches, Task 54's faces, a blob over three batches),
`ComputeVolumeCorrectionRate, InBatches_...` (four batches), `BuildPressureEquations, CancelBetweenBatches_IsCancelled`
(a hook at the third load).
- [ ] Commit: `Build the pressure equations in batches`.
### Task 76: The ladder in batches
**Kind:** numerics. **Review:** Opus: is rung 1 independent of the cut? **Needs:** Task 75, Task 42. **Touches:**
`pressure_ladder_cpu.cc`, `pressure_ladder_steps.h`, `tests/pressure/ladder_in_batches.test.cc`. **Brief:** Design 5 F,
18; alone the pass takes 4 sweeps. Functional: rows `InBatches_SameRungsAsOnePiece`, `InBatches_SameOutputAsOnePiece` (a
sealed blob over three batches; the batched room and a drop beyond it, 1e-12), `InBatches_SymmetricAndPositive`.
- [ ] Commit: `Build and apply the pressure ladder in batches`.
### Task 77: `SolvePressure` in batches
**Kind:** numerics. **Review:** Opus: are sweeps A to D the one-piece arithmetic, nothing written before acceptance?
**Needs:** Task 76, Task 56. **Touches:** `pressure_solve_cpu.cc`, `pressure_solve_steps.h`,
`tests/pressure/pressure_solve_in_batches.test.cc`. **Brief:** Design 5 F; the six steps of
`<proc-solve-pressure-in-batches>`. Functional: rows `TwoCellFixturesInATallGrid_SameAsOnePiece` (`BuildTallBoxGrid(1,
{4, 4, 32})`, `kSolid` elsewhere), `CancelBetweenBatches_ReturnsCancelledOutputsUntouched` (7th load),
`FailureInOneBatch_PublishesNothing` (NaN in the last batch: `kNotFinite`, that cell), `SweepsPerIteration` (3; 4 with a
sealed blob). Rejects: outputs per batch.
- [ ] Commit: `Solve for the pressure in batches`.
### Task 78: The pieces in batches
**Kind:** numerics. **Review:** Opus: is each entry written by exactly one batch? **Needs:** Task 77, Task 58.
**Touches:** `solve_pieces_cpu.cc`, `solve_pieces_steps.h`, `tests/pressure/pieces_in_batches.test.cc`. **Brief:** Each
piece one sweep; blob, material and free-solid buffers whole. Functional: rows `CheckFlowImbalance,
InBatches_SameReportAsOnePiece`, `CoupledSolvePieces, InBatches_SameAsOnePiece`, `CoupledVelocityPieces,
InBatches_SameAsOnePiece` (`BuildTallBoxGrid(1, {4, 4, 32})`, the solid in 3 batches).
- [ ] Commit: `Run the pressure pieces in batches`.
### Task 79: Batches on the GPU: copies and partials
**Kind:** device. **Review:** Opus: does only the staging slice cross? **Needs:** Task 78, Task 60. **Touches:**
`solve_batches_cpu.cc`, `solve_batches_steps.h`, device files of `solve_batches`. **Brief:** `GatherBlocksIntoPiece` and
one block's group partial. Device files on `BuildTallBoxGrid(0.1, {8, 8, 64})`; `gpu`: `ApplySolveBatches,
OnGpu_SameCutAsCpu`, `WriteBatchValues, OnGpu_LoadedEqualsWholeThroughTheMap`.
- [ ] Commit: `Copy solve batches on the GPU`.
### Task 80: Batches on the GPU: the building stages
**Kind:** device. **Review:** Opus: is the batched build on the GPU `_SameFields` as one piece? **Needs:** Task 79,
Task 75. **Touches:** `pressure_equations_gpu.cu`, `air_pockets_gpu.cu`, `volume_correction_gpu.cu`,
`material_boundary_gpu.cu`, `tests/pressure/equations_in_batches_on_gpu.test.cc`. **Brief:** `gpu`:
`BuildPressureEquations, InBatchesOnGpu_SameFieldsAsOnePieceOnGpu`, `FindAirPockets, InBatchesOnGpu_SameFields` (Tasks
74, 75 scenes).
- [ ] Commit: `Build the pressure equations in batches on the GPU`.
### Task 81: Batches on the GPU: the ladder and the solve
**Kind:** device. **Review:** Opus: does the 128^3 box keep the one-piece iteration count; is the stack entry raised?
**Needs:** Task 80, Task 77, Task 47. **Touches:** `pressure_ladder_gpu.cu`, `pressure_solve_gpu.cu`,
`solve_pieces_gpu.cu`, `pressure_memory_estimate.cc`, `pressure_solve.no_gpu.test.cc`,
`tests/pressure/pressure_solve_in_batches_on_gpu.test.cc`. **Brief:** `gpu`: `SolvePressureInBatches,
OnGpu_WithinToleranceOfOnePieceOnGpu` (Task 82 scenes), `OnGpuTwice_SameFields`, `OnGpuTwoCuts_SameFields`,
`TwoMillionEquationsInBatches_Converges` (128^3, loaded a quarter: prints seconds and bytes per iteration); `no_gpu`
`BatchedLayoutOnGpuWithoutAGpu_IsRunOnCallFailed`.
- [ ] Commit: `Solve for the pressure in batches on the GPU`.
### Task 82: Scenes: a batched solve against one piece
**Kind:** integration. **Review:** Opus: are the three cuts `_SameFields`, each analytic expectation kept? **Needs:**
Task 78, Task 61, Task 62. **Touches:** `tests/pressure/batched_scenes.test.cc`. **Brief:** Design "Batched against one
piece" rows: 8 block layers or more; one piece and loaded 3, 5, 7 times `CountBlocksInLargestLayer`. Functional:
`HydrostaticColumn_...` (0.4 x 0.4 x 1.6, w 0.025, H 1.43), Review Focus 5 (32^3 at w 0.0625, 1e5 Pa),
`TwoBlobsOneSealed_...`, `FreeSolidAcrossBatches_...`, `WaterOnSnowLayer_...` (16 x 16 x 32, one step),
`SealedGasAcrossBatches_...` (6.5625 Pa, 1e-9), `FitsOnlyInBatches` (half the one-piece `kRunOn` bytes),
`RepeatRun_SameFields`. Largest 32,768 cells x 4 runs: under 60 s release.
- [ ] Commit: `Test batched pressure solves against one piece`.
### Task 83: Comment pass, hand-over and push
**Kind:** mechanical. **Review:** Sonnet, scoped to: files changed by three or more tasks, `docs/gpu-runs.md`, the
as-built list. **Needs:** every task. **Touches:** those files, `docs/gpu-runs.md`,
`tools/check_rules_allowed_names.txt` (if asked). **Brief:** Reread each file changed by three or more tasks
(`pressure_equations_cpu.cc`, `solve_pieces_cpu.cc`, `pressure_solve_cpu.cc`, `pressure_ladder_cpu.cc`,
`liquid_surface_cpu.cc`, `pressure_buffers.h`, `pressure_memory_estimate.cc`) as a C++ programmer new to fluids;
comments only, each fix a new commit. Report each design section delivered differently (every "Plan decision").
`docs/gpu-runs.md`: pressure "compiled, not run", its `gpu` and `no_gpu` programs, what to look for. Full gate on the
tip; push `rebuild`; read CI once.
- [ ] Commit, push, read CI: `Record pressure as compiled for the GPU and not run`.

## For later modules (not tasks of this plan)

- **Guided free solids (old Task 47a; A59, Ruling 9):** `AllowedMotions` in `FreeSolidInertia`, the guided
  `ComputeGuidedInverseMass`, `ComputeGuidedSolidMotion`, the `column_count > 0` blob join, design rows
  `HingeColumn_...`, `GuidedFreeSolid_...`, `TiltedRailInLiquid_...`, `HingedBodyInLiquid_...`, `AxisAlignedGuides_...`:
  a group run with the solids module after its `solids/guide_math.h` task.
- **Loading `was_solved` and `cell_was_solved` into a grid piece (Ruling 17):** the step's or the batches' plan.
- **Deep liquid without particles (old Task 63; A64):** `is_grid_only_region` and its two tests: the cell resize plan's
  later group of that name.
- **Open for the owner** (design 11): the material's own stiffness in the solve; the sealed gas elimination unproved;
  `solve_piece_share` and the room `4 max_cells`; streaming the geometry.

## Coverage: every section 7 row of design 05 and its task

| Design 7 row | Task |
|---|---|
| `ComputeFlowImbalance, OneFaceInflow_IsPositive`; "Check is independent" | 38; 39 |
| "Clipping, flat surface"; `ComputeDistanceToSurface, AllZeroMask_IsNoLiquid` | 24 |
| "Hydrostatic column", "Driven solid, swept volume", "Static drop", `SolvePressure, WritesStepArrays` | 48 |
| "Two cells", "Linear pressure in a sealed cube", `CancelSet_...`, `FreeSolidRankOne_...` | 44 |
| "Sealed container moved as one"; "Two blobs, one sealed" | 49 |
| "Sealed blob, one side pushed in", "Errors", `ComputeBlobOfCell`, `SealedBlobCheck, WhenRatesApplied` | 34 |
| "Step limit"; "Pressure law" (round trips; incompressible build) | 9; 10, 33 |
| "Air pocket law"; "Air pocket classes" | 10; 30 |
| "Equations are symmetric and positive"; `ComputeEquationIndexes, MatchesBuild` | 33; 32 |
| "Ladder", `FirstRungMembersShareOneBlock`, `BlobOfTwentyEquations_...`, `DirectSolveRoomFull_...` | 41 |
| "Ladder as preconditioner" | 42 |
| "Open sea" (dispersion; relaxation); "Repeat run" | 13; 14; 52 |
| `ComputeBlockedCornerAreas, SumsToBlockedArea`; "Cell eighths and centres" | 6; 26 |
| `kGas, SameAsLiquid`, gas at the surface, `RisingGasPressure...`, "Two liquids at rest" | 50 |
| `ParticlesSizedToTheirCell_NoAirInsideCoarseCells`; `ToName`; `ToPressureFailure` | 21; 5; 5 |
| `<Function>, <ImpossibleState>_IsInternalFault` (one per state) | 5, 17, 21, 24, 30, 32 |
| `FailedCall_LaterReadersAreWrongStageOrder`; `FailedSolve_MarkIsZero` | 46 |
| `IntoRunMemory_HandsOutExactlyTheEstimate` (one piece; batched); `RunMemoryOneByteShort_...` | 17; 71; 17 |
| `ComputeGuidedInverseMass, SixAxisColumns_IsInverseMass`; the five guided rows | 12; later |
| `ComputeMaterialFaceCoefficients`, `ComputeGasSqueezeAllowance`, `ComputeMaterialVelocityAfterPressure` | 53 |
| `MaterialFaceBetweenTwoCells`, `OneSolvedEnd`, `AtCoverageVelocity`, `MaterialFaceErrors` | 54 |
| Ladder `MaterialFacesInRungZero`, `SymmetricAndPositiveWithMaterialFaces`; `MaterialFacesAccepted_...` | 54 |
| `SymmetricAndPositiveWith...` (both), `AirEndPrecedence_SealedBlobFirst`, `SealedBlobElimination_...` | 55 |
| `LiquidUnderSealedBlob_...`, `TwoBodiesOfWater...`, `SealedBlobErrors_...`, ladder blob row, `BlobForms...` | 55 |
| `LiquidCellUnder...` (two), `MaterialFlowFromPressure`, `SealedBlobRowChecked`, `Coupling...` (two) | 56 |
| The six A24 rows; the six A26/A27 rows | 57; 58 |
| `CoupledSolvePieces` and `CoupledVelocityPieces`: `OnGpu_EqualsCpu`; `InBatches_...` | 60; 78 |
| Snow and floating layer rows; sealed gas column and heated pocket rows | 61; 62 |
| `ApplySolveBatches` (three rows); `BuildSolveBatchesMemoryEstimate, MatchesAllocatedBytes` | 69 |
| `WriteBatchValues`, `ReadBatchValues`, `WriteBatchGroups`, `LoadSolveBatch`, `ReadSolveCopyReport` | 70 |
| `BatchedLayout_EntriesSplitByWhere`; `WriteSnapshotRange`; `JoinLabelsAcrossBatches` | 71; 72; 73 |
| `InBatches_...`: pockets, boundaries; equations, volume correction, `CancelBetweenBatches_IsCancelled` | 74; 75 |
| Ladder in batches (three); `SolvePressureInBatches` (five); `CheckFlowImbalance, InBatches_...` | 76; 77; 78 |
| Batched against one piece, scene rows (seven) | 82 |
| Python reference; Lean; against the proof of concept | 63; 64; 65 |
| GPU rows; 2 million equations; batched on the GPU | each device task; 52; 79 to 81 |
| `BuildPressureMemoryEstimate, OnGpuEntries_CountedWithoutAGpu`; shared headers compiled | 16; each |
