# Rebuild Viscosity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task
> by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `src/fluidity/viscosity/`: the rate points of the deformation rate (stretch, edge shear, fitted shear),
the two passes, the velocity solve, and the joint velocity-pressure solve that calls pressure's pieces, with sealed gas
blobs, near material faces, free solids, the slip length and the viscous push on every solid inside it; the advice and
the capability check; on the CPU and (compiled, not run) on the GPU. The batched layout is not built.

**Architecture:** Namespace `fluidity::viscosity`, two parts in one folder (design decision 34). The operator part (rate
points, passes, velocity solve, push on solids) includes from pressure only `geometry_snapshot.h`, `geometry_types.h`
and `viscosity_geometry.h`. The joint part (`solve_viscosity_and_pressure.*`, `pressure_failure_mapping.h`) alone
includes pressure's equations, buffers, pieces and errors; a rule of `tools/check_rules.py` checks it. Each operation
has one public header, a private `_cpu.cc`, and on the GPU a `_gpu.cu` declared in a private `_gpu.h`; both halves call
a shared `<operation>_steps.h`. Solids, materials and the step are not built: their records (decision 38) are
viscosity's own, filled by hand in the tests.

**Tech Stack:** `AGENTS.md` "Language" (host C++23, device C++20 subset); Typst, CeTZ; Python standard library.

**Spec:** `docs/superpowers/specs/modules/06-viscosity-design.md` ("the design"; "D3" is its section 3, "D5 step 7" a
step of section 5, "decision N" its section 11) as edited on 2026-12-21, and design 05 (pressure) as built. Revisions
are listed in `2026-11-14-rebuild-06-viscosity-revisions.md` beside this file, never in it.

## Global Constraints

- **Authority.** `AGENTS.md` and `docs/glossary.md` on `rebuild` govern names, comments, structure, tests, the gate and
  commits (never the planning checkout's `AGENTS.md`). D3 is the contract: a task implements what it names exactly;
  anything else it decides is a "Plan decision", listed at hand-over. If the design is wrong: stop BLOCKED with a
  counterexample (grid, place, expected, actual); no corrected rule is built before its defining test.
- **Every task** is one checkbox: failing tests first, see them fail, implement, see them pass, the gate, one commit.
  The heading is the commit subject; the bold number on the checkbox line is the task's number, which `Needs:` lists.
  New public names go in the message; glossary entries and paper text go in the commit of the code that needs them. A
  "design test" is a section 7 entry with its setup, expected value and tolerance.
- **Briefs and reviews.** At dispatch the coordinator copies each design section a brief names into the brief file and
  adds "Consumes, checked": each consumed name with the header declaring it on the branch. An Opus review answers the
  numbered questions with a traced example each, and two more: "which plausible wrong implementation do the tests
  accept?" and "is every number a new comment states true?". `Rejects:` names one the tests must reject. A Sonnet review
  keeps to its scope.
- **Paths.** A `Touches` path is under `src/fluidity/viscosity/` unless it starts with `tests/`, `reference/`, `docs/`,
  `tools/`, `pressure/` (`src/fluidity/pressure/`) or names a root file; a `main:` path without a folder is under
  `native/src/`. A new file goes in its folder's `CMakeLists.txt`; a new shared header gets its
  `.shared.gpu_compile.test.cu` (neither repeated). Shared test code is in `testing/`, library
  `fluidity_viscosity_test_support` linking `fluidity_pressure_test_support` and what that links.
- **Tests.** Unit: one call or a short hand list, beside its header (`<header>[.<topic>][.no_gpu|.gpu].test.cc`), at
  most 50 ms in debug; one joint solve of one step on a scene of at most 64 cells is a unit. Functional: every loop over
  generated input, every-thread replay, larger scene, joint solve over several steps and run of many steps, in
  `tests/viscosity/<what it exercises>.test.cc`, `TIER functional`, at the sizes given. "Identical" is every field by
  `ToFieldWords` and every double to the bit. Every scene test of the joint solve prints its outer and inner iteration
  counts (decision 36). Known-open (decision 41): the test is `DISABLED_<Name>_KnownOpen`; a second ctest entry runs it
  with `--gtest_also_run_disabled_tests`, `WILL_FAIL TRUE`, labels `cpu;viscosity;functional;known_open`;
  `docs/known-open-physics.md` gets a paragraph with the measured numbers.
- **Scene sizes (coordinator Ruling 23).** Every functional scene runs within 60 s in release on the CPU. Each scene
  task gives the domain, cell width `w`, solids and slip lengths, poses, ends, `dt` and step count. Estimates take one
  operator use at 1e-7 s a cell (release, one thread), 30 outer iterations, two inner solves per outer iteration (the
  candidate of D5 step 9 and the direction of step 11, as `main:mac_viscous_pressure_3d.cc:333, 417`) and the inner
  bound `12 sqrt(1 + 24 N)`, `N = nu dt / w^2` (design section 6): about `6e-6 s x cells x steps x inner`. Task 23
  prints the measured seconds per operator use and cell and the counts, and probes the outer count of a closed 3D box;
  the coordinator redoes later estimates with them. A scene over 60 s at its stated size, or whose outer loop reaches
  `max_pressure_iterations` (256, `kPressureSolveDidNotConverge`), stops BLOCKED with the printed counts and seconds:
  the coordinator picks the smaller size or takes the outer count to the owner (decision 36); no implementer cuts a
  size. A CPU size smaller than design 06's: the test comment names both, and the design size, `dt` and steps are a
  GPU-run item in `docs/gpu-runs.md` (Task 43).
- **Scene solids and steps (Rulings 32, 33).** The domain box is one solid with one slip length; a solid that needs
  another slip length is its own fixed `contact::Box`, with the domain box's side there open or beyond it (D5 "Slip
  length"). Every channel is at least two cells across. Rigid motion runs on a liquid block in air, no solid touching
  it. A multi-step free-solid scene holds the pose and geometry built at the start; only the velocities advance (Tasks
  23, 29). A face given at a profile on a closed side is given "(both arrays)" (design decision 47): in
  `velocity_before_pressure` and in the geometry's `solid_normal_velocity` (`pressure/liquid_surface.h:118`), so its
  `solid_volume_rate` is `A x profile`. Every solid has slip length 0 unless its task sets one.
- **Gate.** Stage, `uv run python tools/check_commit.py`, commit. `--speed quick` while working, `commit` before each
  commit (it prints `DEFERRED cuda`), `full` only before the push. Never `git stash`; no background process.
- **CUDA check.** The commit gate defers CUDA. At each "CUDA check" line the coordinator runs `uv run python
  tools/check_commit.py --speed gpu`: after a device task's implementer commits and before its review, and after each
  group of shared-header tasks. Briefs say: "the commit gate defers CUDA; your GPU code compiles at the coordinator's
  CUDA check, before review". A failure there is fixed by a new commit of the same task. A viscosity CUDA object killed
  for lack of memory goes into `CUDA_HEAVY_OBJECTS` of `tools/check_commit.py` (its Ninja object,
  `src/fluidity/viscosity/CMakeFiles/<target>.dir/<file>.o`, as the pressure entry there), in that new commit.
- **Git.** Local on `rebuild`; one push at the module end after a `full` gate (Task 43); CI read once; no pull request;
  `main` and other remote branches untouched. A fix is a new commit, never a rebase or fixup. No trailer, tool or model
  name in a message; each commit gets its session note (`tools/add_session_note.py`), not pushed. Device code: last line
  `GPU: compiled, not run`. `main` is Y-up, read with `git show main:<path>`, never built or checked out; rotate with
  the matrix `{1,0,0},{0,0,-1},{0,1,0}`.
- **Implementer warnings.** (1) No local reuses a namespace constant's, member's or outer local's name. (2) No
  `std::vector` range `insert`, `assign` or range constructor: `resize` and a loop. (3) Never `memcmp` a padded struct.
  (4) No paper source line starts with `=`, `-`, `+` or `N.`. (5) No exceptions; never `std::expected::value()`. (6) No
  name, comment or commit message with refuse, band, tank, tile, slab, rows, family, margin, nudge, sample, gap, kernel,
  qualify, validate, provider, defect, or a `View` suffix; "level" only in "size level"; "row" only in "matrix row".
  `contact::SolidVelocitySample` keeps its name.
- **Errors.** `ViscosityError` has 20 values in D3's order, ending `kInternalFault`, `kOutOfMemory`; `ViscosityFailure`
  has `PressureFailure`'s five fields and layout. `BufferError`, `GridFailure` and `RunOnError` map in
  `failure_mapping.h` (operator; viscosity calls no transfer function); pressure failures in
  `pressure_failure_mapping.h` (joint), total. A state no input produces is `kInternalFault` in every build, listed
  under `Fails:`, reached by a test through a private form. The reported failure has the smallest key: a `kPass<Items>`
  per item kind of the `_steps.h`, then the item.
- **Validity marks (decisions 39, 43).** Read: `GeometrySnapshot::step_try` and `arrays_step_try`,
  `CellsFromParticles::step_try`, `PressureEquations::step_try`, the buffers' rate-point mark. Equations of another
  build are found by the first pressure piece the joint solve calls (`ComputeFaceInertia` returns `kWrongStageOrder`,
  mapped one to one): viscosity cannot read the pressure buffers' build number. Written: the rate-point mark,
  `SolvedArrays::step_try`. A mark of 0 or of an older call is `kWrongStageOrder`; another grid version or block count
  is `kWrongGridVersion`.
- **Order of sums (decision 9).** Rate points by block, then `CellId`, kind, axis pair, quarter. Every dot, total and
  the power lost: one partial per block, then `math::TreeSum` in block order. A per-solid sum: per block its members
  ascending, then `TreeSum`. A per-face sum: one thread, the list by face in order. No floating-point atomics.
- **Constants:** `kMaxFacesPerRatePoint` and `kMaxRatePointsPerCell = 15` (D3); `kMaxNearbyFaces = 216`, window `-1.5 h
  < x <= 1.5 h` in whole quarter widths, size levels within one; `kMaxFitPositions = 217` (216 faces and the solid
  point); fit thresholds `1e-4` (D3 `fitted_change.h`); inner `max_iterations = 256`, tolerance `1e-10`;
  `kept_response_count` and `max_pressure_iterations` as D3 `ViscositySettings`; `kSolidPlaneTolerance = 1e-9` (D3
  `deformation_rate.h`: a solid plane on the cell face planes, a cell crossed by a solid, a closed face piece).
- **Tolerances** (design section 6): CPU against GPU, rate point coefficients and weights `1e-15 + 1e-13 |value|`, the
  others as written there; analytic tests as section 7.
- **GPU.** As pressure: GPU code reads the snapshot through `GeometrySnapshotOnProcessor`; a failing item offers its key
  by `atomicMin` to the buffers' status record; a second launch writes the `ViscosityFailure`. A device task for `<op>`
  creates `<op>_gpu.h`, `<op>_gpu.cu`, `<header>.no_gpu.test.cc` (`GpuWithoutAGpu_IsRunOnCallFailed`),
  `tests/viscosity/<op>_steps_in_every_thread_order.test.cc` (`grid/testing/thread_replay.h`, launch order and reverse,
  against the CPU) and `tests/viscosity/<op>_on_gpu.test.cc` (`OnGpu_MatchesCpu`, `OnGpuTwice_SameFields`). Its
  `<op>_gpu.h` states `k<Op>StackBytes` (the largest local memory per thread of the file's functions, from `-Xptxas=-v`,
  the largest over the preset's architectures) and declares `Read<Op>StackOnGpu`; its GPU test pins the number; the task
  adds the constant to `kViscosityStackBytes` (`viscosity_stack_gpu.h`, Task 20), the pattern of
  `pressure/pressure_stack_gpu.h`. A rate point thread reads its fit positions through its `grid::NearbyFaceList` by
  index (`ComputeFittedChangeFrom`), never from an array of `kMaxFitPositions` positions (8,680 bytes).
- **Shared headers read on the device:** no `std::array`, no `<expected>`, no grid value type, no namespace-scope array
  indexed at run time; a fixed-size member is a C array with `NOLINTNEXTLINE(modernize-avoid-c-arrays)`. Bodies number
  steps `// Step N:`.

## Before you start

On `rebuild`: foundation, contact, grid, particles, transfer and pressure are built; Task 0 is done. Prove it, expecting
exit 0: `cd /Users/tychota/Documents/Code/openSource/FluidiTy-rebuild && uv run python tools/check_commit.py --speed
full`. Consumed names are in `src/fluidity/{base,grid,contact,particles,transfer,pressure}/*.h` and their `testing/`
folders (pressure's scene files among them). The gate runs every `reference/**/*_test.py`.

## Review Focus

1. **The sign of the stretch invariant with a driven solid** (`rate_from_solids` makes the stretch point equal
   pressure's flow imbalance in every cell with an equation). Pinned: Task 15 `StretchMatchesPressureWithDrivenSolid`.
2. **The choice of four fit positions in a nearly dependent set.** Pinned: Task 10, the Python cases.
3. **One source for each value at a material face:** a near face pointing at a blocking face repeats its values bit for
   bit; the blocking velocity after the joint solve is the solved `w` of the near face, not the A24 elimination.
   Pinned: Task 29 `BlockingFaceValuesDiffer_IsBadInput`, `BlockingVelocityIsSolvedMaterialFaceAndBlobEquationAccepted`.
4. **The mark on failure.** Every output keeps its bytes and `SolvedArrays::step_try` is 0. Pinned: Task 33.
5. **Which face an edge point reads at a solid** (rule M, rule (a), decision 46): new method, not a port. Pinned: Task
   14a's hand cases, checked by Tasks 16 and 27, and Task 17's fit check.

### Defer the CUDA step at commit speed and cap its build jobs
- [x] **0.** Done on `rebuild` before this plan: commits `a7b8cbff`, `69c080d9`, `6967caee`.

### Say in pressure's solve header that the joint solve writes its arrays
- [ ] **1.** **Kind:** mechanical. **Review:** Sonnet, scoped to: comments only; each claim true of design 06 decision
  39. **Needs:** none. **Touches:** `pressure/pressure_solve.h`. **Brief:** Decision 39. The comments of `SolvedArrays`
  and `SolveSettings` (`pressure_solve.h:55-109`) name `SolvePressure` only. Say that
  `viscosity::SolveViscosityAndPressure` writes the same arrays and sets `step_try` the same way, and that there
  `blocking_material_velocity_after_pressure` holds the solved velocity of the near material face pointing at each
  blocking face. No code changes; the gate's tests stay as they are.

### Check that only the joint solve includes pressure's solve headers
- [ ] **2.** **Kind:** integration. **Review:** Opus: (1) does the rule cover every file of the folder but tests and
  `testing/`? (2) does it pass a joint file and fail an operator file? **Needs:** none. **Touches:**
  `tools/check_rules.py`, `tools/check_rules_test.py`. **Brief:** D3 "Two parts", decision 34. Rule
  `viscosity-pressure-include`: a file under `src/fluidity/viscosity/` whose stem is not `solve_viscosity_and_pressure*`
  or `pressure_failure_mapping`, outside `testing/` and with no `.test.` in its name, may include from
  `fluidity/pressure/` only `geometry_snapshot.h`, `geometry_types.h`, `viscosity_geometry.h`. Add it to the rule list
  and the docstring's list of covered files. Unit (`check_rules_test.py`, temporary files): an operator file including
  `pressure_equations.h` fails; `solve_viscosity_and_pressure_cpu.cc` including it passes; `rate_points_cpu.cc`
  including `geometry_snapshot.h` passes; a test including `pressure_solve.h` passes. Rejects: a rule that checks
  headers only (a `_cpu.cc` slips through).

### Describe the rate points, solids and the liquid surface
- [ ] **3.** **Kind:** numerics. **Review:** Opus: (1) does `<proc-build-rate-points>` match D5 steps 1 to 5? (2) are
  the weights `2 mu V` and `4 mu V` and the sign of `rate_from_solids` the design's? **Needs:** none. **Touches:**
  `docs/method-paper/fluidity-method.typ`, `docs/glossary.md`. **Brief:** Design sections 5 (steps 1 to 5, 5.6), 8 items
  1 to 5. `<sec-viscosity>`, `<eq:deformation-rate>`, `<eq:viscosity-equations>`, `<sec-viscosity-rate-points>`,
  `<sec-viscosity-solids>` (D5 step 3, decision 46: cells crossed by a solid give fitted points; rule M; rule (a), the
  solid's face on the face plane, `d = h/2`, coefficient `0.5 / sqrt(d (d + lambda))` with its force and power
  derivation; the fitted solid point on the nearest solid of finite slip length, sorted by its surface point; no solid
  point for `lambda = +infinity`), `<sec-viscosity-surface>` (a surface cell whose centre is in air keeps its stretch
  points); `<proc-build-rate-points>` numbered 1 to 5. Cite [8], [21]. Glossary: rate point, stretch point, edge shear
  point, fitted shear point, the list by face, `rate_from_solids`, slip length, crossed by a solid, read face, missing
  face, solid-flow face. `point_weight` comes with its code (Task 7). Rejects: the stretch invariant written with
  outflow minus inflow (the sign of `ComputeFlowImbalance` reversed).

### Describe the two loops, the coupled terms and the exclusions
- [ ] **4.** **Kind:** numerics. **Review:** Opus: (1) does `<proc-solve-viscosity-and-pressure>` match steps 6 to 12,
  with the diagonal direction and no ladder? (2) are the A24, A26, A27 equations those of D5 "Coupled terms"? **Needs:**
  3. **Touches:** `docs/method-paper/fluidity-method.typ`, `docs/method-paper/references.typ` (only absent entries:
  Uhlmann 2005, Navier 1823, Hammerquist and Nairn 2017), `docs/glossary.md`. **Brief:** Design sections 5 (steps 6 to
  12, "Coupled terms", 5.7, 5.8), 8 items 6 to 8. `<sec-viscosity-solve>`, `<sec-viscosity-coupled>`,
  `<sec-viscosity-exclusions>` (the four, three targets, the flags, and `kSolveInBatchesNotSupported`),
  `<sec-viscosity-advice>` with the sentence of section 8 word for word; `<proc-solve-viscosity-and-pressure>` numbered
  6 to 12; one sentence that the batched form is deferred. Cite [9], Uhlmann 2005, Navier, Hammerquist and Nairn 2017
  (5.8). The derivations of the coupled terms come with Task 24. Rejects: the outer direction written as pressure's
  ladder (decision 36 keeps the diagonal direction).

### Draw the viscosity figures
- [ ] **5.** **Kind:** mechanical. **Review:** Sonnet, scoped to: each figure shows what section 8 lists; labels
  resolve; no overlap. **Needs:** 4. **Touches:** `docs/method-paper/figures/viscosity_{rate_points,size_change,
  two_passes}.typ`, `docs/method-paper/fluidity-method.typ`. **Brief:** Section 8 "Figures"; load `drawing-with-cetz`,
  use `figure_style.typ`; each caption says the one thing to see.

### Add the viscosity errors and the module's build lines
- [ ] **6.** **Kind:** mechanical. **Review:** Sonnet, scoped to: 20 values in order, the asserted layout, the mapping
  against the test's table. **Needs:** none. **Touches:** `viscosity_error.h`, `viscosity_error_message.{h,cc}`,
  `failure_mapping.h`, `viscosity_error_message.test.cc`, `failure_mapping.test.cc`, `CMakeLists.txt` (new), the root
  `CMakeLists.txt` (`add_subdirectory(src/fluidity/viscosity)` after pressure, `CMakeLists.txt:76-81`),
  `tests/CMakeLists.txt`, `tests/viscosity/CMakeLists.txt` (new). **Brief:** D3 `viscosity_error.h`,
  `viscosity_error_message.h`, `failure_mapping.h`; decision 43. `static_assert` size 32, offsets 0, 4, 8, 16, 24.
  `ToViscosityFailure` of `GridFailure`, `(BufferError, bytes_asked)`, `RunOnError`; `kNone` asserts. Unit: `ToName,
  EveryError` (the stable codes test), `ToMessage, EveryError_IsDistinctAndNotEmpty`, `ToViscosityFailure,
  EveryMappedValue`, `ViscosityFailure, Default_HasNoIndexes`. Rejects: `kRunMemoryTooSmall` mapped to
  `kBuffersTooSmall`.

### Add the rate point types and the weight formulas
- [ ] **7.** **Kind:** numerics. **Review:** Opus: (1) is the edge weight the volume-weighted harmonic mean? (2) does a
  shared header name a grid value type? **Needs:** 6. **Touches:** `deformation_rate.{h,test.cc}`,
  `deformation_rate.shared.gpu_compile.test.cu`, `docs/glossary.md`. **Brief:** D3 `deformation_rate.h` (with
  `kMaxRatePointsPerCell` and `kSolidPlaneTolerance = 1e-9`), D5 step 1 and the weights of steps 2 and 3, decisions 42,
  46. `DeformationRatePoint`, `RatePointKind`, `FaceCoefficient`, `ComputeShearWeight`, the mixture viscosity,
  `ComputeViscousEffectPerStep`. Glossary: `sample_weight` becomes `point_weight` in the same commit. Unit:
  `ComputeStretchWeight(2, 1e-6)` is 4e-6; `ComputeShearWeight` of volumes `{1, 1, 1, 1} x 1e-6` m3 and viscosities `{1,
  1, 1000, 1000}` is `4 x 1.998001998 x 4e-6 = 3.196803197e-5` (the halves `2 / (1 + 1/1000)`); of volumes `{1, 3, 0, 0}
  x 1e-6` and viscosities `{1, 10, 5, 5}` is `4 x (4 / 1.3) x 4e-6 = 4.923076923e-5`; a wet quarter of viscosity 0 gives
  0; the mixture of two ingredients; `ComputeViscousEffectPerStep, MatchesDefinition`; sizes by `static_assert`.
  Rejects: an arithmetic mean (7.75 Pa s in the second case), a mean by mass.

### Add the viscosity advice numbers
- [ ] **8.** **Kind:** numerics. **Review:** Opus: (1) is the ratio `4 N / (1 - own_motion_kept)` empty at
  `own_motion_kept = 1`? **Needs:** 6. **Touches:** `viscosity_advice.{h,cc,test.cc}`. **Brief:** D3
  `viscosity_advice.h`, 5.8, decision 24. Unit: the six A57 tests of section 7, and `ComputeFourCellFeatureChange,
  SmallD_KeepsEveryDigit`: viscosity 1e-11 Pa s, 1000 kg/m3, 1 s, 0.01 m (`D = 1e-10`), expected `x - x^2 / 2` with `x =
  pi^2 D / 4 = 2.4674011e-10`, `1e-12` relative. Rejects: `expm1` replaced by `1 - exp` (error near `4e-7`).

### Define the face positions a fitted rate point reads
- [ ] **9.** **Kind:** definition. **Review:** Opus: (1) is the reference independent of the grid's nearby-face search?
  (2) complete (both window ends, a size change, a grid edge)? **Needs:** 6. **Touches:**
  `testing/nearby_face_positions_reference.{h,cc,test.cc}`, `tests/viscosity/nearby_face_positions.test.cc`. **Brief:**
  D3 `fitted_change.h` (`NearbyFacePosition`, `kMaxNearbyFaces`, the candidates' rule), D5 step 3. The reference states
  the grid's whole rule from `grid::GeometricGrid` boxes: every face piece of the axis that belongs to the active cell
  holding the cell centre or to an active cell touching it (sharing a face, an edge or a corner), whose size level is
  the cell's minus 1, the same or plus 1, and whose centre satisfies `-6 < 4 (x_f - x_p) / h <= 6` on each axis, exactly
  (the positions are dyadic); sorted by (squared offset, face place index). Unit on `pressure::BuildTwoLevelGrid`;
  functional on the first 100 of `BuildShuffledRandomGrids()`; the checker names "closed window at both ends", "same
  size level only" and "two size levels". Task 17 passes it.

### Fit the change through four nearby positions
- [ ] **10.** **Kind:** numerics. **Review:** Opus: (1) does the choice follow `main:liquid_adaptive_step_3d.cc:98-173`
  step by step? (2) are the offsets in cell widths before the tests? (3) does the reader form pick as the sorted order
  does? **Needs:** 9. **Touches:** `fitted_change.{h,test.cc}`, `fitted_change.shared.gpu_compile.test.cu`,
  `reference/viscosity/fitted_change.py`, `reference/viscosity/fitted_change_test.py`,
  `tests/viscosity/data/fitted_change_cases.txt`, `tests/viscosity/fitted_change_reference.test.cc`. **Brief:** D3
  `fitted_change.h` (both forms, `kMaxFitPositions`, `NearbyFacePosition::sort_key`), decisions 44, 46. Base the
  smallest key; first `|d|^2 >= 1e-4`; second `|first x d|^2 >= 1e-4`; third `|normal . d| >= 1e-4`; exact through four.
  The reader form picks each position as the smallest key among the candidates that pass its test; the array form calls
  it. Python with `fractions`, 40 cases: one with no solid point (a slip length +infinity: the exact fit through four
  faces only); one whose solid point a slip length moves one cell width (picked by its surface key, fitted at the moved
  offset); a tie in distance (the lower face place index decides); a nearly dependent set (third rejected at `0.99e-4`,
  taken at `1.01e-4`); too few faces (`kTooFewNearbyFaces`). Unit: a linear field fitted exactly at four positions; both
  forms the same bits on the 40 cases; `kMaxFitPositions + 1` positions `kInternalFault`. Rejects: the independence test
  on unscaled positions; three positions accepted; a reader form that takes the first passing candidate in index order;
  the solid point sorted by its moved offset.

**CUDA check** (group: Tasks 7, 10, shared headers).

### Check what a scene asks of viscosity
- [ ] **11.** **Kind:** numerics. **Review:** Opus: (1) are the flags those of 5.7 for a free box at rest, a sphere and
  a turned driven box? (2) is a plane at 0.1 m with `w` 0.005 m on the cell planes, and one `2 x kSolidPlaneTolerance x
  w` off not? **Needs:** 6. **Touches:** `viscosity_capability.{h,cc,test.cc}`. **Brief:** D3 `viscosity_capability.h`,
  5.7, decisions 41, 46. Unit: tests "Each exclusion" (four, in enum order) and "`ViscositySceneSummary`, flags of 5.7"
  (the step's rule written out in the test, with the solid-plane test and the thin solid cases of that row). Rejects: a
  free solid at rest that leaves `has_inclined_solid` false; a plane tested against the planes of the smallest cells
  only (a plane at `1/n` off a cell of width `2/n` passes).

### Build the viscosity buffers and their memory estimate
- [ ] **12.** **Kind:** integration. **Review:** Opus: (1) does each estimate entry match one array? (2) is
  `max_loaded_blocks > 0` rejected before any allocation? **Needs:** 7. **Touches:** `viscosity_buffers.{h,cc,test.cc}`,
  `viscosity_memory_estimate.{h,cc,test.cc}`. **Brief:** D3 `viscosity_buffers.h`, `viscosity_memory_estimate.h`;
  section 6's table; decisions 28, 40. The rate-point mark and the status record live here. Unit:
  `BuildViscosityBuffers, MaxLoadedBlocksAboveZero_IsSolveInBatchesNotSupported`,
  `IntoRunMemory_HandsOutExactlyTheEstimate`, `RunMemoryOneByteShort_IsOutOfMemory` (one byte short, in every build, as
  `pressure/pressure_buffers.test.cc:618`; magnitude the bytes of the piece that did not fit); one estimate entry per
  array; the 0.5 M cell estimate near 1.09 GB (section 6). The CPU copy of the push on solids is a `Buffer<double>` of
  six entries per solid until Task 26 declares `ViscousPushOnSolid` (48 bytes). Rejects: the face inertia entry sized
  per cell.

### Add the viscosity test scenes
- [ ] **13.** **Kind:** mechanical. **Review:** Sonnet, scoped to: each scene matches its section 7 setup; Z up; each
  solid and slip length as below. **Needs:** 12. **Touches:** `testing/viscosity_scenes.{h,cc,test.cc}`,
  `CMakeLists.txt`. **Brief:** Section 7 setups and its note on held poses; D5 "Slip length" (Ruling 32). Plan decision:
  namespace `fluidity::viscosity::testing`; `ViscousScene` owns the data of a scene (grid, pressure buffers, geometry,
  equations through pressure's testing helpers, the blocking face list, the solids and their slip lengths) as plain
  members; Tasks 15 and 23 add the accessors that fill `RatePointInputs` and `ViscosityInputs` from it. The settings are
  structs given to `BuildViscousScene`. Solids ascend by `solid_id`: the domain box, the fixed boxes, then the moving
  solids. The geometry's solid distance is the smallest `contact::ComputeDistanceToSolid` over them (closed domain sides
  only), with the scene's blocking materials in the solid field as pressure's scenes put them. Plane rule (Ruling 52,
  stated here once): every viscosity scene with a solid plane, built on pressure's builders too, sets a solid distance
  within `kSolidPlaneTolerance x w_min` of 0 to exactly 0 (`w_min` the smallest cell width of the scene; pressure's
  geometry tests exact zero, `pressure/geometry_clip_math.h:330-345`) with `SnapSolidDistance(distance, w_min)` of
  `viscosity_scenes.h`, applied in the distance function a builder takes (`BuildEquationSceneFromFunctions`,
  `pressure/testing/pressure_scenes.h:607`; `BuildSnowLayerScene` fills its own and cannot), and runs the pre-check
  `CheckSolidFacesClosed(scene, solid_id)` of `viscosity_scenes.h` (`absl::Status`, else BLOCKED: no cell beside the
  solid crossed (pressure's geometry), every solid face closed, every solid cell `kSolid`, no blocking face of the
  scene's (filtered) list beside a cell of `solid_id`); Tasks 29, 32 and 39 call it too. Planes lie on lattice planes.
  A channel one cell across between two closed sides closes whole (`geometry_clip_math.h:325-334`): two cells across y.
  `ShearChannelSettings {layout, n, ratio, top_speed, dt, profile, base_slip_length, plate_slip_length}` is `main`'s
  Couette strip turned Z up: `kSameSize` 2 x 2 x n cells of `1/n` m over `[0, 2/n]^2 x [0, 1]`; `kSizeChange` cells of
  `1/n` for `z < 0.5` and `2/n` above, over `[0, 4/n]^2 x [0, 1]`; viscosity 1 below z 0.5 and `ratio` above, 1000
  kg/m3, no gravity. Solids: the domain box, its x and y sides closed, bottom and top open, slip length +infinity; the
  base, a fixed `contact::Box` filling z in `[-0.25, 0]` and running past the domain in x and y, slip length
  `base_slip_length` (default 0); the top, a driven `FlatSolid` at z 1 (normal -z) moving +x at `top_speed`, slip length
  `plate_slip_length` (default 0). The X faces at both x ends (closed by the domain box) are given at `profile` (both
  arrays). `PlanarExtensionSettings {layout, n, ratio, dt}`: n x 2 x n cells over `[0, 1] x [0, 2/n] x [0, 1]`
  (`kSizeChange`: `2/n` for `x >= 0.5`, y extent `4/n`), viscosity 1 for `x < 0.5`, the domain box closed on every side
  with slip length +infinity, every boundary face given at `u = (x - 0.5, 0, 0.5 - z)` (both arrays: the normal
  component in `solid_normal_velocity`). `LiquidBlockInAirSettings {layout, n, solids}` (rigid motion, Tasks 15, 17, 18,
  23, 27; `solids` a list of free `contact::Box`, empty by default, planes on the lattice, slip length 0, snapped): n^3
  cells of `1/n` m over `[0, 1]^3` (`kSizeChange`: cells of `2/n` for `z >= 0.5`, the block across the change), liquid
  the cube `[2/n, 1 - 2/n]^3` (on the lattice of both layouts), 1000 kg/m3, viscosity 1, no gravity, air around it; the
  domain box (closed, slip length +infinity) is `2/n` from the liquid. The units use n 8 (512 cells, `kSizeChange` 288;
  within 50 ms in debug), Task 23's functional run n 16. `SyrupColumnSettings`: 0.1 x 0.1 x 0.2 m, w 0.0125 (8 x 8 x 16
  cells), syrup 10 Pa s 1400 kg/m3 to z 0.145, open top, the domain box (sides and bottom closed) slip length 0.
  `ClosedBoxSettings {n, w, density, viscosity}` (Tasks 16, 23): n^3 cells of `w` full of liquid at rest, the domain box
  closed on every side, slip length 0, no other solid. `FloatingCubeSettings {domain, w, cube, densities, viscosity}`:
  Task 30 builds the free cube scenes of Task 32 with it at their stated sizes and Task 32 reuses them; Task 39 builds
  its round solids the same way. The pose and geometry are fixed at build (Ruling 33); the step loop is Task 23's. Unit:
  `BuildViscousScene, ShearChannel_HasGivenInletFaces` (at each end X face `velocity_before_pressure` is the profile and
  the geometry's `solid_volume_rate` is `A x profile`, A the face area; `face_inertia` 0),
  `ShearChannel_SolidsAndSlipLengthsInOrder` (domain box +infinity, base 0, plate 0; at z 0, x ends included, the face
  rule (a) meets is the base box's), `FloatingCube_EighthsSumToFilledVolume`,
  `FloatingCube_FacesAtNonBinaryPlanesClosed` (w 0.01, cube 0.04 to 0.06 m), `LiquidBlockInAir_NoSolidTouchesLiquid`,
  `LiquidBlockInAir_FreeBoxFacesClosed` (a box on the lattice, snapped).

### Define the edges and faces that get a rate point
- [ ] **14.** **Kind:** definition. **Review:** Opus: (1) is the reference from cell geometry, not from the build's
  rule? (2) complete (size change, solid, inclined solid, surface, two viscosities, zero weight)? **Needs:** 13.
  **Touches:** `testing/rate_point_sets_reference.{h,cc,test.cc}`, `tests/viscosity/rate_point_sets.test.cc`. **Brief:**
  D5 steps 2 and 3, decisions 35, 46. Stretch: one per axis for each cell of the range with `filled_volume > 0` (a
  `kAir` surface cell included). Edge shear: each cell edge whose four touching cells have one size and none of whose
  cells at the edge is crossed by a solid (open volume share or a face piece's open area share strictly between
  `kSolidPlaneTolerance` and `1 - kSolidPlaneTolerance`), with a positive `ComputeShearWeight` (zero weight: no rate
  point); else a fitted point per quarter. Reference from `grid::GeometricGrid` boxes. The liquid geometry on each
  random grid comes from pressure's testing `BuildEquationSceneArrays` (`pressure/testing/pressure_scenes.h`):
  `BuildSurfaceFromFunction` with a plane surface tilted 20 degrees and `BuildSolidFromFunction` with a box turned 30
  degrees about Z and an axis-aligned box `0.3 w` off the cell planes, two ingredients of viscosity 1 and 0 split by a
  plane. Functional on the first 100 shuffled grids; the checker names "a stretch point for an empty cell", "edge points
  across a size change", "an edge point beside a cell crossed by a solid" and "a rate point of zero weight". Task 14a
  calls its crossed-cell test. Tasks 15 to 17 pass it.

### Define which faces an edge point reads at solids
- [ ] **14a.** **Kind:** definition. **Review:** Opus, independent of the design's author: (1) is the reference built
  from contact's shapes, pressure's geometry and plain index lists only, never from `rate_point_steps.h` or Task 26's
  records? (2) does every case of the table hold when worked again by hand? (3) does each tolerance case sit on the side
  the table says, after Task 13's snap? **Needs:** 14. **Touches:** `testing/edge_rules_reference.{h,cc,test.cc}` (with
  the two scene builders), `tests/viscosity/edge_rules.test.cc`, `tests/viscosity/data/edge_rule_cases.txt`. **Brief:**
  D5 step 3 (crossed by a solid, rule M, rule (a)), "Stick" (m2), "Slip length", 5.7, decision 46 (owner W1, option D).
  The reference states each rule whole: the crossed-cell test (Task 14's one function), the solid-plane test on
  `contact::Solid` shapes; rule M's class of each face of a pair; rule (a)'s solid (candidates as the design: boxes,
  flat solids, plates, the domain box's closed sides, the flat caps of a world-axis cylinder; its face on the plane
  through `Q`, the extent widened by the tolerance, the lower index on a tie), `d = h/2`, coefficient `0.5 / sqrt(d (d +
  lambda))`, velocity at `Q`; the faces a fitted point reads. Its interface (design section 7, "The edge rules":
  `EdgeRuleScene`, `ComputeEdgeRuleResult`, `ComputeReadFaces`, `CheckEdgeRules`, `MakeEdgeRuleScene(ViscousScene)`,
  `BuildRandomGridEdgeRuleScene`) uses no record of Task 26. Both builders return an owning `EdgeRuleSceneData` (vectors
  of solids and near face places; the scene views it); `MakeEdgeRuleScene` reads `is_free` from the scene's free-solid
  records (those it hands the joint solve), not a driven plate. Tasks 16 and 27 adapt to it. Case table:
  - channel n 4 (`ShearChannelSettings` `kSameSize`, w 1/4): interior bottom XZ edge (base box; 4 1/m at base slip
    length 0, `4 / sqrt(3) = 2.309401` 1/m at `w`); x-end bottom edge (partner the given end face, a solid-flow face;
    the base box, not the domain box); x-end mid-height edge (`du_x/dz`: both solid-flow faces; `du_z/dx`: the domain
    box's x side, 0); y-side XY edge (the domain box, 0); closed-box corner (`ClosedBoxSettings` n 2, w 0.1: the domain
    box, `d = w/2`, rate 1 1/s);
  - two fixed boxes touching along an edge line, and two overlapping with faces on one plane (the face the pair meets;
    the lower index); a fixed box whose edge lies on the edge line (`Q` on the face's border counts);
  - a free cube on the cell planes (`FloatingCubeSettings`): a corner edge (m3, rule (a), `R` at `Q`, `d = w/2`) and a
    pair on its side plane (both m3, rule (b)); a near material face (m2, `+-8` 1/m at w 1/8):
    `LiquidBlockInAirSettings` `kSameSize` n 8, the layer z in `[1/4, 3/8]` listed as near faces by this task, every
    face of it within 1.5 cell widths (`kFitReach`, D3) of a liquid cell;
  - a cylinder with its axis along Z and a cap on the cell plane z 1/2 (w 1/8), the pair across the cap: rule (a) takes
    the cap, `d = w/2`; fixed, the velocity 0; free, `R xi` at `Q` with (m3) on `F`;
  - an air face (m4, rule (b): Task 16's surface edge, `-/+ 5` 1/m) and an air face on a closed side (the stretched
    layer's x end above the surface, Task 36's 16 x 2 x 16 grid built here: m4, rule (b)); a fitted cell beside a fixed
    box `0.3 w` off the cell planes: the faces inside the box stay out of its fit;
  - tolerance, after Task 13's snap: a box plane `0.5 x kSolidPlaneTolerance x w` off a face plane on either side of it
    and the settling cube's plane at 0.04 m with w 0.01 (not a binary fraction): the face closed, `kLiquidToSolid`, a
    solid-flow face, the box cells `kSolid`, no cell crossed; `2 x` off (not snapped: off the planes, crossed); the
    square of Task 39 at 0.1 m with w 0.005 m (on the planes, no cell crossed). Unit: the reference gives each case.
    Functional: on Task 13's channel, closed box and liquid block and the first 100 of `BuildShuffledRandomGrids()` with
    an axis-aligned `contact::Box` on dyadic lattice planes of each grid (not snapped: pressure's builders give the
    distance) and one `0.3 w` off them, through `BuildRandomGridEdgeRuleScene` (grids and distance functions as Task 14
    builds them, the box passed as the shape too), every same-size edge's pair faces get one class, every rule (a) solid
    has a face through `Q`, every `d` is `h/2`, and the crossed-cell test and the solid-plane test agree at that box. A
    disagreement in Tasks 16, 17 or 27 stops that task BLOCKED with the case. Rejects: a class from face inertia alone
    (the x-end solid-flow faces read as missing); a cylinder's cap that slides.

### Build the stretch points
- [ ] **15.** **Kind:** numerics. **Review:** Opus: (1) is the invariant's sign the design's, with `solid_volume_rate`
  the value pressure uses? (2) does a `kAir` cell with `filled_volume > 0` keep its stretch points, with no equation
  check anywhere? **Needs:** 14. **Touches:** `rate_points.h`, `rate_points_cpu.cc`, `rate_point_steps.h`,
  `rate_points.stretch.test.cc`, `tests/viscosity/rate_points_stretch.test.cc`. **Brief:** D3 `rate_points.h`
  (`BuildRatePoints`, `RatePointsSnapshot`, `ReadRatePoints`; `RatePointInputs` with `grid`, `block_range`, `geometry`,
  `cells_from_particles`, `ingredient_viscosity`, `solids`, `solid_slip_length`, `face_inertia`,
  `velocity_before_pressure`, `step_duration`; Task 26 adds the rest), D5 steps 1, 2 (revised C1); the marks. Unit:
  rigid translation and rotation on `LiquidBlockInAirSettings` n 8 (stretch rates 0), the "Material sets" test,
  `BuildRatePoints, StretchMatchesPressureWithDrivenSolid`, `SurfaceCellWithCentreInAir_KeepsStretchPoints`,
  `SlipLengthWrongSize_IsBadInput`, `SlipLengthNegative_IsBadInput`, `SlipLengthNaN_IsBadInput`; stale geometry is
  `kWrongStageOrder`. Functional: test "Stretch points match pressure" (100 random fields), compared in the cells with
  an equation only. Rejects: the opposite flow imbalance sign; a dropped `rate_from_solids`; the weight on the open
  volume or the divisor on the filled volume (a partly filled cell: `filled_volume 0.5 w^3`, `open_volume 0.75 w^3`).

### Build the edge shear points and stick to solids
- [ ] **16.** **Kind:** numerics. **Review:** Opus: (1) does rule M classify in the design's order, a solid-flow face
  read at its solid flow? (2) is rule (a)'s solid the one with a face on the plane through `Q`, with `d = h/2` and
  coefficient `0.5 / sqrt(d (d + lambda))`, 0 at `+infinity` and `1 / h` at 0? (3) does rule (b) take the smallest
  squared offset with an open connection and both faces read, ties by lower `FacePlaceIndex`? **Needs:** 14a, 15.
  **Touches:** `rate_points_cpu.cc`, `rate_point_steps.h`, `rate_points.shear.test.cc`,
  `tests/viscosity/rate_points_shear.test.cc`. **Brief:** D5 step 3 (crossed cells, same-size edges, rule M, rules (a)
  and (b), the connection check), step 5 (solid-flow faces given at their solid flow), "Slip length", decisions 27, 46;
  the port of `main:viscosity.cc:965-1194` (rule (b); `main` has no solid rule there, decision 46). Rule M and rule (a)
  are step functions of `rate_point_steps.h`. Every coefficient below is observed as the stored coefficient divided by
  `sqrt(dt x point_weight)`; a rate at given faces, whose stored coefficients are 0 (step 5), as the point's rate at the
  given velocity (`E u + g`). Unit, on a same-size grid of `w = 0.1` m in linear shear `u_x = 2 z`: every XZ point
  `shear / 2 = 1`; an edge under the liquid surface, on `LiquidBlockInAirSettings` `kSameSize` n 10 (the block's top at
  z 0.8, two cells of air above): the derivative along Z takes the pair one cell lower, its coefficients `-/+ 0.5 / w =
  -/+ 5` 1/m, and the rate is still 1; two replacement pairs at equal squared offset: the one with the lower
  `FacePlaceIndex`; two wet quarters touching only through a closed face: `kLiquidAtEdgeNotConnected` with the edge's
  cell; a wet edge whose missing face has no replacement pair with an open connection: `kNoFacePairForShear`. Corner and
  end edges, `BuildRatePoints, CornerCell_PicksBaseNotDomainSide`, on `ShearChannelSettings` `kSameSize` n 4 (2 x 2 x 4
  cells of w = 1/4 m, top speed 1, `u_x = z`, ends given in both arrays):
  - the bottom XZ edges at x = w read the base box: coefficient on the partner face `0.5 / (w/2) = 4` 1/m with base slip
    length 0, `0.5 / sqrt((w/2)(1.5 w)) = 4 / sqrt(3) = 2.309401` 1/m with base slip length `w`, 0 with `+infinity`;
  - the bottom XZ edges at the x ends (x = 0 and x = 2w, partner face the given end face, a solid-flow face) read the
    base box's face at z 0, not the domain box's x side (perpendicular to x): rate `1/2` with base slip length 0, `1 /
    (2 sqrt(3)) = 0.2886751` with base slip length `w` (an energy measure); reading the domain box gives 0;
  - the top XZ edges, x ends included, read the plate: rate `1/2`;
  - the XY edges at a y side read the domain box: coefficient 0, free slip. `BuildRatePoints,
    SolidFlowFace_ReadAtSolidFlow`: the same channel with the end faces' `velocity_before_pressure` set to 7 m/s and
    their solid flow at the profile: every rate as above. `BuildRatePoints, NavierSlipForce_IsMuAUOverHPlusLambda`
    (section 7): the channel n 4, plate slip length 0, base slip length `lambda = w`, `u_x = (z + lambda) / (1 +
    lambda)` with the ends given at it: the slip term's force on each bottom X face, summed in the test from
    `ReadRatePoints` as `point_weight x coefficient x rate`, is `mu A U / (H + lambda) = (1/16) / 1.25 = 0.05` N (A =
    `w^2`), the net viscous force on every solved X face 0, `1e-12` relative to 0.05 N. Closed box, `BuildRatePoints,
    ClosedBoxCorner_FiniteStick`: `ClosedBoxSettings` n 2, w 0.1, the X faces on the x = 0 side given at 0.1 m/s in both
    arrays: the XZ edge at x = 0, z = 0 (both partner faces given) has `d = w/2` and rate `0.5 x 0.1 / (w/2) = 1` 1/s;
    the build succeeds (no `kNotFinite`). Functional: `CheckEdgeRules` on every edge of these scenes and of Task 14a's
    100 grids. Rejects: the rate form `0.5 / (d + lambda)` (the Navier force a third of 0.05 N); the nearest solid to
    `Q` by distance (the tie with the domain box's x side at every x-end edge: rate 0); a solid-flow face read at
    `velocity_before_pressure`; a replacement pair that shares no open connection with the edge.

### Build the fitted points, the list by face and the given faces
- [ ] **17.** **Kind:** numerics. **Review:** Opus: (1) does the list by face list the same pairs as the points? (2) is
  the order that of step 4? (3) is the solid point on the surface of the nearest solid of finite slip length, moved
  `lambda` into it and sorted by its surface point? (4) do only read faces enter a fit, by `ComputeReadFaces`?
  **Needs:** 10, 14a, 16. **Touches:** `rate_points_cpu.cc`, `rate_point_steps.h`, `rate_points.fitted.test.cc`,
  `tests/viscosity/rate_points_fitted.test.cc`. **Brief:** D5 steps 3 (fitted, through `ComputeFittedChangeFrom` on the
  `NearbyFaceList`, rule M's read faces only), 4, 5, decision 46 (the solid point: the nearest solid of finite slip
  length seen from the covered centre within one cell width, the lower index on a tie, projected onto its surface, then
  moved `lambda` into it, its `sort_key` the surface point's); Task 9's and Task 14a's references. Unit: linear shear
  across a size change; `BuildRatePoints, FittedSolidPoint_OnNearestFiniteSlipSolid` (Rulings 38, 42;
  `ShearChannelSettings` `kSizeChange` n 4, base slip length 0, top speed 1, ends given in both arrays): the four big
  cells (the layer `z in [1/2, 1]`, w 1/2 m) each touch the plate, an x side and a y side, so the covered centre is
  `(1/6, 1/6, 5/6)` in the cell `[0, 1/2]^2 x [1/2, 1]`, 1/6 m from all three; the domain box (+infinity) gives no solid
  point, the plate does. Plate slip length 0, `u_x = z`: the solid point is at `z = 1`, every coefficient finite, every
  big cell's XZ fitted point `1/2`. Plate slip length `1/2` m, the Navier profile `u_x = z / 1.5` (ends given at it):
  the solid point is at `z = 1.5`, where the profile reaches the plate's speed, and every big cell's XZ fitted point is
  `1/3` (`1e-12` relative); a point left at `z = 1`, or moved to `z = 0.5`, misses; with every face at rest and the
  plate at 1 m/s, each big cell's XZ fitted point has a nonzero `rate_from_solids` (the solid point, key 0.31, third
  after the cell's own two X faces at 0.25, is one of the four picks; sorted by its moved point, key 2.31, it is not,
  and the value is 0: wall-rules investigation, H5). A small cell beside a y side and no other solid has no solid point;
  tests "Rigid translation" and "Rigid rotation" (about Z and about `(1, 1, 1) / sqrt(3)`, 1 rad/s) for every rate
  point, edge and fitted, on both layouts of `LiquidBlockInAirSettings` n 8; `BuildRatePoints,
  RatePointsOrderedByBlockThenCellIdThenKindThenAxes`; too many points `kBuffersTooSmall`. Functional: Task 9's and Task
  14's checkers pass; `BuildRatePoints, FittedPointsReadOnlyReadFaces`: on Task 14a's 100 grids (the box `0.3 w` off the
  planes included) and on this task's channels, the faces each fitted point takes are among `ComputeReadFaces(scene,
  cell, axis)` and every read face in its window is taken (owner W1). Rejects: a fit that takes a closed face inside a
  fixed box or an (m3) face; the list by face built by a scan in place order; a solid point moved by +infinity (NaN
  coefficients); the covered centre used as the solid point (the plate's speed at `z = 5/6`); the solid point sorted by
  its moved point.

### Apply the two passes and find the power lost
- [ ] **18.** **Kind:** numerics. **Review:** Opus: (1) are both passes gathers in a fixed order? (2) is the power lost
  block partials then `TreeSum`? **Needs:** 17. **Touches:** `viscosity_passes.h`, `viscosity_passes_cpu.cc`,
  `viscosity_pass_steps.h`, `viscosity_passes.test.cc`, `tests/viscosity/passes_symmetric.test.cc`. **Brief:** D3
  `viscosity_passes.h` (`ComputeScaledPointRates`, `ComputeMomentumFromVelocity`, `ComputePowerLostToViscosity`, as
  declared there with the material face and free solid arrays; null and checked here, used from Task 27), D5 steps 7 and
  8. Unit: power lost of linear shear `mu shear^2 V` on both layouts of the channel; rigid motion 0 (the liquid block, n
  8); a non-null material face array while the rate points hold none is `kBadInput`. Functional: test "Symmetric and
  never negative" (100 random pairs, both layouts). Rejects: a power lost summed in place order.

### Build the rate points on the GPU
- [ ] **19.** **Kind:** device. **Review:** Opus after the CUDA check: (1) does every launch read the snapshot through
  `GeometrySnapshotOnProcessor`? (2) does the fit read through the `NearbyFaceList`? **Needs:** 18. **Touches:** device
  files for `rate_points` (with `kRatePointStackBytes`, `ReadRatePointStackOnGpu`). **Brief:** Section 6; global "GPU".
  GPU tests of section 7 for the rate points and the list by face.

**CUDA check** (device; also covers the shared steps of Tasks 15 to 18).

### Run the two passes on the GPU and measure the stack
- [ ] **20.** **Kind:** device. **Review:** Opus after the CUDA check: (1) is the `kDriverStack` entry the largest of
  the measured frames, as pressure's? **Needs:** 19. **Touches:** device files for `viscosity_passes` (with
  `kViscosityPassStackBytes`), `viscosity_stack_gpu.{h,cu}` (new), `viscosity_memory_estimate.{cc,test.cc}`,
  `tests/viscosity/viscosity_stack_on_gpu.test.cc`. **Brief:** Section 6; D3 memory estimate (the stack entry);
  `pressure/pressure_stack_gpu.h` and `pressure/pressure_memory_estimate.test.cc` as the pattern. `kViscosityStackBytes
  = std::max({kRatePointStackBytes, kViscosityPassStackBytes})`, `ReserveViscosityStackOnGpu`,
  `ComputeViscosityResidentThreadsOnGpu`; CPU test `ViscosityStack, EntryIsAtLeastTheFrameOfEveryGpuFile`; GPU test
  `ViscosityStack, EveryFunctionFrame_AtMostTheEntry`. Tasks 34 and 35 add their constants to the max.

**CUDA check** (device).

### Solve the velocity on the CPU
- [ ] **21.** **Kind:** numerics. **Review:** Opus: (1) does it recompute the true error when the running error passes,
  and accept only if that passes too, as D5 step 9 and `main:viscosity.cc:1486-1502`? (2) is the diagonal scaled for two
  size levels? **Needs:** 18. **Touches:** `velocity_solve.h`, `velocity_solve_cpu.cc`, `velocity_solve_steps.h`,
  `velocity_solve.test.cc`. **Brief:** D3 `velocity_solve.h` (`VelocitySolveSettings`, `VelocitySolveReport`,
  `SolveVelocity` as declared, the material face and free solid arrays null here, used from Task 28), D5 step 9, section
  6's bound on the inner count. Plan decision: the start is `x = 0`. Unit: shear wave decay without pressure (`1 / (1 +
  dt nu k_h^2)`, `1e-9`; scene: `ShearChannelSettings` `kSameSize` n 16, plate at rest, base and plate slip length 0,
  `u_x = sin(pi z)` at the cell centres, zero at both domain sides so rule (a) at `w/2` acts as the odd mirror and the
  decay factor is exact; the x-end faces given (both arrays) at the decayed profile `sin(pi z) / (1 + dt nu k_h^2)`, so
  the exact answer has zero stretch everywhere); 256 iterations without the tolerance is `kVelocitySolveDidNotConverge`.
  Rejects: an unscaled diagonal.

### Map every pressure failure to a viscosity failure
- [ ] **22.** **Kind:** mechanical. **Review:** Sonnet, scoped to: the table of D3 is total and each test value.
  **Needs:** 6. **Touches:** `pressure_failure_mapping.h`, `pressure_failure_mapping.test.cc`. **Brief:** D3 "The total
  map", decision 43. Unit: test "`ToViscosityFailure`, every pressure value" (19 values; indexes, magnitude and limit
  carried). Rejects: `kNotConverged` mapped to `kInternalFault`.

### Solve viscosity and pressure together on the CPU
- [ ] **23.** **Kind:** numerics. **Review:** Opus: (1) does the outer loop use the diagonal direction and pressure's
  pieces in D5's order? (2) is the mark 0 from the start and set last? **Needs:** 1, 2, 21, 22. **Touches:**
  `solve_viscosity_and_pressure.h`, `solve_viscosity_and_pressure_cpu.cc`, `solve_viscosity_and_pressure.test.cc`,
  `tests/viscosity/joint_solve.test.cc`, `tests/viscosity/data/joint_solve_uncoupled_words.txt`,
  `testing/viscosity_scenes.{h,cc}`. **Brief:** D3 `solve_viscosity_and_pressure.h` (with
  `ViscosityInputs::blocking_material_faces`), D5 steps 6 to 12, decisions 35, 36, 39. This task adds to Task 13's
  scenes the accessors that fill `ViscosityInputs` and `RunViscousSceneSteps` (Ruling 33): it holds the pose and
  geometry built at the start; each step it rebuilds the equations from that geometry with the velocity before pressure
  = the last solved velocity plus `g dt` at each solved face (a given face keeps its given value), then calls
  `SolveViscosityAndPressure`; Task 29 adds a free solid's motion before pressure (its last solved motion plus `g dt` on
  V). Writes `pressure::SolvedArrays` and its mark; `ViscousCouplingArrays` empty. No stretch point is checked against
  an equation (decision 35 revised). Passing `face_inertia` or the motion before pressure in `ViscosityInputs` is
  `kBadInput`; a `blocking_material_faces` span of another size than the equations' count is `kBadInput`. Unit (one step
  on the channel n 4, 2 x 2 x 4 cells): `WritesSolvedArraysAndMark`; equations of a rebuilt `PressureBuffers`
  `kWrongStageOrder` (from `ComputeFaceInertia`); `BlockingFacesSpanWrongSize_IsBadInput`. Functional:
  `RunViscousSceneSteps, TwoSteps_EqualTwoChainedCalls` (the channel n 4, two steps against two hand-chained
  rebuild-and-solve calls, identical); linear shear, `ShearChannelSettings` n 16, ratio 1, top 1, dt 0.005, 10 steps,
  both layouts (about 1 s); test "Nearly inviscid" on the same channel; test "Rigid rotation" on
  `LiquidBlockInAirSettings` n 16, both layouts, the rotation about the block centre (about Z, then about `(1, 1, 1) /
  sqrt(3)`, 1 rad/s), one step of dt 0.005: velocity unchanged to `1e-9` relative. `JointSolve, OuterCountProbe`
  (decision 36, review 2): one step of `SyrupColumnSettings` (dt 0.005) and one of `ClosedBoxSettings` n 20, w 0.005 (a
  closed box 0.1 m, 20^3 cells, slip length 0), syrup 10 Pa s 1400 kg/m3 under gravity from rest, dt 0.002 (at most
  about 20 s at 256 outer iterations); each expects success. Each test prints its counts and the seconds per outer
  iteration and per operator use and cell. An outer loop that reaches 256 here stops the task BLOCKED with the counts:
  the owner meets decision 36 before Task 32. The test writes the FNV-1a 64 digest of the `ToFieldWords` of each output
  of the two linear shear cases into the data file once (with `FLUIDITY_WRITE_VISCOSITY_DATA=1`) and checks them on
  every other run. Rejects: the mark set before the last array.

### Define the coupled terms on a small dense system
- [ ] **24.** **Kind:** definition. **Review:** Opus, independent of the design's author: (1) re-derive the A24 blob
  equation, the A26 near-face unknown and the A27 free-solid block from the continuous equations; do they match D5
  "Coupled terms"? (2) is the dense system symmetric and positive? **Needs:** 23. **Touches:**
  `testing/coupled_terms_reference.{h,cc,test.cc}`, `docs/method-paper/fluidity-method.typ`. **Brief:** D5 "Coupled
  terms", decision 38 (reconcile-todo item 23). Write `M`, `E`, `W`, `D` of section 5 by hand for a scene of eight
  cells: one sealed blob, one near face, one free solid. Unit: the reference is symmetric and positive; one step solved
  densely. A wrong derivation: BLOCKED with the counterexample. Tasks 25, 27 to 29 compare with it.

### Couple sealed gas blobs in the joint solve
- [ ] **25.** **Kind:** numerics. **Review:** Opus: (1) does the blob equation enter the outer loop as in pressure?
  **Needs:** 24. **Touches:** `solve_viscosity_and_pressure_cpu.cc`, `solve_viscosity_and_pressure.coupled.test.cc`,
  `tests/viscosity/joint_solve.test.cc`. **Brief:** D5 "Sealed gas", decision 13. Equations with sealed blobs are
  accepted; `sealed_gas_pressure` written on success. Equations with blocking faces and no near faces stay `kBadInput`
  until Task 29. Unit: the dense reference's blob step. Functional: `CouplingAbsent_SameBytesAsBefore`: "before" is Task
  23's digests in `tests/viscosity/data/joint_solve_uncoupled_words.txt`, which the two linear shear cases must still
  give. Only Tasks 37, 38 and 40 may rewrite the file, when a lift changes the rate points of the size-change channel on
  purpose, with the reason in the commit message. The two cases call no libm function beyond `sqrt` (no turn, no
  trigonometry), so the digests are the same on Windows and macOS. Rejects: the blob pressure taken one step late.

**CUDA check** (group: Tasks 21 to 25, shared steps).

### Add the records of solids beside a viscous liquid
- [ ] **26.** **Kind:** numerics. **Review:** Opus: (1) are the sizes 32, 112 and 48 bytes, at the offsets of D3? (2)
  are a `material_faces` or `free_solids` span out of order or of a bad value, a motion span of the wrong size and a
  free solid's nonzero slip length rejected by `BuildRatePoints`? **Needs:** 7, 17. **Touches:**
  `viscous_solid_types.{h,test.cc}`, `viscous_solid_types.shared.gpu_compile.test.cu`, `rate_points.h`,
  `rate_points_cpu.cc`, `docs/glossary.md`. **Brief:** D3 `viscous_solid_types.h` (offsets written there), decisions 38,
  45. `RatePointInputs` gains `material_faces`, `free_solids`, `free_solid_motion_before_pressure`. Unit: sizes and
  offsets by `static_assert`; defaults (`kNoBlockingFace`); `BuildRatePoints, MaterialFacesOutOfOrder_IsBadInput`,
  `FreeSolidMotionWrongSize_IsBadInput`, `FreeSolidSlipLengthNonzero_IsBadInput`. Rejects: a record with padding left in
  the middle (the GPU copy reads another layout).

### Add near faces and free solids to the rate points and passes
- [ ] **27.** **Kind:** numerics. **Review:** Opus: (1) is the solid coefficient `R` stored beside every point that
  reads a solid of any motion kind? (2) a second free solid in one point folded at its velocity before pressure? (3) do
  the GPU halves of Tasks 19 and 20 pass only the empty value? (4) does (m2) take `d = w/2` and (m3) the free box's face
  through `Q`? **Needs:** 14a, 24, 26. **Touches:** `rate_points_cpu.cc`, `rate_point_steps.h`,
  `viscosity_passes_cpu.cc`, `viscosity_pass_steps.h`, `rate_points_gpu.cu`, `viscosity_passes_gpu.cu`,
  `rate_points.solids.test.cc`, `tests/viscosity/rate_points_solids.test.cc`. **Brief:** D5 step 3 (rule M: (m2), (m3)),
  "Velocity unknowns", "Stick", decisions 18, 19, 26, 46; D3 `viscosity_passes.h` (the material face and free solid
  arrays now used). The new step inputs (near faces, free solids, solid point coefficients) come in one struct whose
  default value means none; the two `_gpu.cu` files change only to pass that default, so they compile at the CUDA check
  after Task 30, and Task 35 fills them. Unit (`LiquidBlockInAirSettings` `kSameSize` n 8 only, w 1/8 m, liquid `[1/4,
  3/4]^3`; its bottom cell layer, z in `[1/4, 3/8]`, a springy layer, every face of it within `kFitReach` of a liquid
  cell a near face (the X faces inside it too); a free box 0.125 m at (0.4375, 0.4375, 0.5625), its planes on the 1/8
  lattice, above the layer; both moving with the rigid field; no solid at rest touches the liquid): `BuildRatePoints,
  RigidTranslationWithLayerAndBox_EveryRateZero`, `RigidRotationWithBox_EveryRateZero`;
  `LayerInterface_StickAtHalfWidth` (the same scene: the interface is the layer's top plane z = 3/8, a cell face plane;
  each near face is missing (m2) and the material's surface is taken there, `d = w/2` = 1/16 m, coefficients `+-0.5 /
  (w/2)` = `+-8` 1/m on the liquid face and the layer face); the dense reference's `E`. Functional: `CheckEdgeRules` on
  every edge of this scene, the near faces and the free box mapped from its records to its two lists. Rejects: the
  torque arm from the centre of the face instead of the point; the near face read as a solved pair face (`+-0.5 / w`).

### Add near faces and free solids to the velocity solve
- [ ] **28.** **Kind:** numerics. **Review:** Opus: (1) is each free solid's 6 x 6 block exact in the preconditioner?
  **Needs:** 27. **Touches:** `velocity_solve_cpu.cc`, `velocity_solve_steps.h`, `velocity_solve.solids.test.cc`,
  `tests/viscosity/operator_with_solids.test.cc`. **Brief:** D5 step 9 with A26, A27; D3 `SolveVelocity`. Unit: the
  dense reference's one step. Functional: `ComputeMomentumFromVelocity, SymmetricWithMaterialAndSolids` (100 random
  pairs). Rejects: the block's diagonal only.

### Add near faces and free solids to the joint solve
- [ ] **29.** **Kind:** numerics. **Review:** Opus: (1) is blocking entry `k` the solved `w` of the near face pointing
  at `k`? (2) are the face inertia and the motion before pressure read from the equations only, and the blocking faces
  from `ViscosityInputs::blocking_material_faces`? **Needs:** 25, 28. **Touches:**
  `solve_viscosity_and_pressure_cpu.cc`, `solve_viscosity_and_pressure.solids.test.cc`,
  `tests/viscosity/joint_solve_coupled.test.cc`, `testing/viscosity_scenes.{h,cc}`. **Brief:** D3
  `ViscousCouplingArrays`, `ViscosityInputs`, D5 "Steps changed", decision 39. The one-source checks of D3
  `viscous_solid_types.h` are here, against `ViscosityInputs::blocking_material_faces`. Each outer iteration the joint
  part gathers into the `pressure::CoupledVelocities` buffer (one velocity per `BlockingMaterialFace`,
  `pressure/coupled_solve_pieces.h:294-297`) the `w` of the near face pointing at each blocking face, and
  `ComputeCoupledPush`'s push per blocking face goes back to that near face only. This task also adds to
  `RunViscousSceneSteps` (Task 23) the free solid's motion before pressure; unit `RunViscousSceneSteps,
  FreeSolidMotion_IsLastMotionPlusGravityDt`. Scenes, built here (every domain box and solid slip length 0): pressure's
  `BuildSnowLayerScene` and `BuildSnowLayerGeometry` (`pressure/testing/snow_layer_scene.h:63-70`) and
  `BuildHeatedPocket` (`sealed_gas_box_scene.h:125`) are in `fluidity_pressure_test_support`: reuse them; write in
  `testing/` only the bath, the gas column and the 475 N/m springs: the springy layer (`kCoarseSnowLayerGrid`, 4 x 4 x 8
  cells of 0.05 m, layer top 0.1 m, liquid to 0.3 m, the 16 top faces springy at 475 N/m each as
  `tests/pressure/snow_layer_scenes.test.cc`); the bath of that file (16 x 2 x 12 cells of 0.025 m, dt 0.01); the gas
  column of `tests/pressure/sealed_gas_scenes.test.cc` (2 x 2 x 16 cells of 0.025 m, water from 0.05 to 0.25 m as that
  file builds it); `BuildHeatedPocket()` coarse (4 x 4 x 8 cells of 0.05 m, liquid to 0.2 m); and the layer scene with a
  free box 0.1 m of 1000 kg/m3, axis-aligned, faces on grid planes, centred at (0.1, 0.1, 0.2): built with pressure's
  `BuildEquationSceneFromFunctions`, the layer's solid distance taken with the box's and snapped by Task 13's plane rule
  (the snow-layer builders fill the distance themselves). The blocking faces are the layer's top only:
  `BuildBlockingMaterialFacesForTest(staggered_grid, geometry, face_mass, 0.0)` returns a `std::vector<
  BlockingMaterialFace>` of every closed Z face between a liquid and a solid cell, the box's too
  (`pressure_scenes.cc:1651-1674`); erase each entry whose `grid::ComputeFacePosition(tables, face_piece_index).z` is
  not within 1e-12 m of `kSnowTopHeight`, then run `CheckSolidFacesClosed` on the box. Unit (one step on one scene of
  `BuildCoupledScenes()`, a few cells each): `BlockingFaceValuesDiffer_IsBadInput`,
  `BlockingFaceWithoutNearFace_IsBadInput`, `TwoNearFacesPointAtOne_IsBadInput`,
  `BlockingVelocityIsSolvedMaterialFaceAndBlobEquationAccepted`, `CouplingSpansWrongSize_IsBadInput`. Functional
  (several joint solves each, one step of each scene above): `ResponseIsLinearWithCouplingTerms` (layer, column),
  `ResponseIsLinearWithMaterialAndSolids` (layer with the box), `NearlyInviscidCoupled_EqualsSolvePressure` (layer,
  column, pocket), `NearlyInviscidWithLayerAndBox_EqualsSolvePressure`. Rejects: `ComputeBlockingMaterialVelocities`
  called after the solve; a check of `face_mass` within a tolerance.

### Find the viscous push on every solid
- [ ] **30.** **Kind:** numerics. **Review:** Opus: (1) is the push `-dt R^T E_s^T W (E x + g)` per solid, block
  partials then `TreeSum`? **Needs:** 29. **Touches:** `viscous_push.h`, `viscous_push_cpu.cc`, `viscous_push_steps.h`,
  `viscous_push.test.cc`, `solve_viscosity_and_pressure_cpu.cc`, `solve_viscosity_and_pressure.push.test.cc`. **Brief:**
  D3 `viscous_push.h` (`ComputeViscousPushOnSolids` as declared), decision 26. Unit (`viscous_push.test.cc`):
  `ComputeViscousPushOnSolids, LinearShearUnderPlate_IsMinusDtMuAUOverH` (channel n 16 at its linear profile, ends given
  in both arrays, the plate's push along x `-dt x mu x A x U / H` over A = 1/64 m2, the x-end edges reading the plate
  like the others: rule (a) by its face at z 1), `NoSolidPoint_IsZero`. Functional
  (`solve_viscosity_and_pressure.push.test.cc` holds the `SolveViscosityAndPressure` suites, in `tests/viscosity/` by
  the functional rule), each on a scene this task builds with Task 13's `FloatingCubeSettings` at the size of Task 32,
  which reuses it: `FreeBox_PressurePlusViscousPushIsMomentumChange` (the settling cube, one step: box 0.1 m, w 0.01,
  cube 0.02 m), `ViscousPushOnSolids_OnePerSolidInOrder` (Task 32's neutral cube in shear, 18^3 cells, one step: four
  entries, the domain box's 0). Rejects: a sum in place order; the force taken at the solid's centre.

**CUDA check** (group: Tasks 26 to 30, shared headers and steps).

### Test sealed gas, a springy layer and snow beside a viscous liquid
- [ ] **31.** **Kind:** numerics. **Review:** Opus: (1) is each expected value derived in the test, not copied? (2) is
  each scene the size below? **Needs:** 29. **Touches:** `tests/viscosity/coupled_scenes.test.cc`,
  `testing/viscosity_scenes.{h,cc}`. **Brief:** The coupled tests of section 7, on Task 29's scenes (reused and written
  there), each run with its pressure file's step and step count, the liquid's viscosity added (estimates all under 20
  s): `ViscousLiquidOnSpringyLayer_InterfaceHoldsAndCarriesTheWeight`: the springy layer, liquid 10 Pa s 1000 kg/m3, dt
  0.01, 500 steps. `LightLayerInViscousLiquid_FloatsAtDisplacedDepth`: the bath, liquid 1 Pa s, 300 steps.
  `LightLayerInViscousLiquid_DecaysAtLeastAsFastAsInviscid`: the same bath, 500 steps, a viscous and an inviscid run.
  `SealedGasAboveViscousColumn_PeriodAndDamping`: the gas column, `mu` 0.1, `dt = 0.1 / omega`, 500 steps (about 8
  periods), viscous and inviscid runs. `SealedGasAboveViscousColumn_StableWhereLagGrows`: the column, `dt = 4 / omega`,
  79 steps. `SealedGasHeatedAboveSyrup_RisesInTheSameSolve`: the heated pocket with syrup, dt 0.03, one step.
  `SyrupOnSnowBed_StaysAtRest`: `kCoarseSnowLayerGrid`, the layer snow (300 kg/m3) material faces, syrup 10 Pa s 1400
  kg/m3 to 0.3 m, dt 0.01, 100 steps. `SpringyLayerDraggedByShear_ReachesLiquidSpeed`: domain `[0, 0.01] x [0, 0.005] x
  [0, 0.0075]` m, w 0.0025 (4 x 2 x 3 cells: two across y, Task 13), the bottom cell layer the springy layer (`sigma` 50
  kg/m2), liquid in `[w, 3 w]`, a driven `FlatSolid` at z 0.0075 moving +x at `1e-3` m/s (slip length 0), the domain box
  closed at the x and y sides and the bottom, top open, slip length +infinity, the X faces at both x ends given (both
  arrays) each step at the 1D implicit reference's profile, dt 0.01, 40 steps. Rejects: a near material face held at its
  velocity before pressure, not solved (the dragged layer stays at rest).

### Test rigid bodies in syrup and the force on solids
- [ ] **32.** **Kind:** numerics. **Review:** Opus: (1) does each solid scene call the solve directly, whatever the
  exclusions? (2) is each scene the size below, and each value that depends on the size derived for it? (3) does each
  multi-step scene hold its pose, as its comment says? **Needs:** 30. **Touches:**
  `tests/viscosity/solid_scenes.test.cc`, `tests/viscosity/liquid_force.test.cc`, `testing/viscosity_scenes.{h,cc}`.
  **Brief:** Section 7 sticking, free solid and force tests with axis-aligned solids; decision 33; Rulings 27 (amended),
  32, 33. Task 30's scenes, every free solid's pose held (`RunViscousSceneSteps`). Gravity 9.81 m/s2 along -z unless
  said. `CubeSettlingInSyrup_StokesLinearity`: closed box 0.1 x 0.1 x 0.1 m (the domain box, every side closed, slip
  length 0), w 0.01 (1,000 cells, the cube 2 cells across), syrup 10 Pa s 1400 kg/m3 filling it, cube 0.02 m of 2800
  kg/m3, axis-aligned, centre (0.05, 0.05, 0.05), faces on grid planes, all at rest; dt 0.02, 25 steps (0.5 s); speed
  the mean of `-V_z` over steps 21 to 25; three runs: `mu` 10, `mu` 20, cube 4200 kg/m3; one held geometry, so the
  ratios test Stokes linearity (about 36 s). `NearWallCorrectedStokes`: that scene's first run, a stated smoke check at
  2 cells: terminal speed in `(0, 0.02405 / 0.5529]` = `(0, 0.04350]` m/s, below the unbounded Stokes speed with the
  shape factor (the box sides only slow it; about 11 s). The design tests (w 0.0025 in the 0.12 x 0.12 x 0.2 m box, 8
  cells across, the bound `[0.7, 1.2] x 0.02405`) are GPU-run items. `NeutralCubeInShear_TurnsAtHalfTheShearRate` (here,
  not after the inclined lift: held, the cube stays axis-aligned, and on the cell planes its cells take edge points):
  domain `[0, 0.12]^3` m, w `0.12 / 18` (5,832 cells, the cube 3 cells across), liquid 1400 kg/m3 at 10 Pa s, no
  gravity; the solids of `ShearChannelSettings` (domain box +infinity with bottom and top open, base box below z 0 and
  top `FlatSolid` at z 0.12 each slip length 0) with the plate moving +x at 0.024 m/s; the X faces at x 0 and 0.12 given
  (both arrays) at `u_x = 0.2 z`; cube 0.02 m of 1400 kg/m3, centre (9.5 w, 9.5 w, 9.5 w) = 0.06333 m, its faces on the
  planes 8 w and 11 w, axis-aligned, at rest in the liquid's linear profile; dt 0.01, 20 steps; turn rate the mean
  `Omega_y` over steps 11 to 20, expected 0.1 rad/s (half the shear rate wherever the cube sits; same cells and run
  time, about 53 s). Each free-cube scene here first runs Task 13's plane rule and `CheckSolidFacesClosed`.
  `FloatingBoxInSyrup_SameRestAsInviscid`: domain 0.12 x 0.12 x 0.12 m, top open (the domain box, slip length 0), w 0.01
  (1,728 cells), liquid 1000 kg/m3 at 10 Pa s to z 0.06, box 0.04 m of 500 kg/m3 axis-aligned, centre (0.06, 0.06, 0.06)
  (its 0.02 m draft), at rest; dt 0.01, 20 steps, and the same scene through `SolvePressure` (about 12 s).
  `BoxInLiquidBlock_MomentumChangedOnlyAtAirEnds`: domain 0.16 x 0.16 x 0.16 m, w 0.01 (4,096 cells), no gravity, a
  liquid cube 0.08 m centred, 1000 kg/m3, 1 Pa s, air around; a box 0.02 m of 1000 kg/m3 at the centre moving +x at 0.01
  m/s in still liquid; dt 0.01, 5 steps; then a springy cube of material faces in the box's place (about 6 s).
  `LiquidForce, ShearedPlate_IsMuAUOverH`: the design size (16 x 18 x 8 cells with the air layers; the domain box, slip
  length 0, is the one solid of the bottom side and the x ends, top open; the X faces at the x ends given (both arrays)
  at `u = U z / H`; dt 0.01, 10 steps, about 7 s). `CouetteFullStick_LinearProfile`, `CouetteFreeSlip_PlugFlow`,
  `CouettePartialSlip_NavierProfile`: `ShearChannelSettings` with `kSameSize`, n 16, the base box's and the plate's slip
  lengths of their design tests (the domain box always +infinity), ends given (both arrays) at each profile, 10 steps;
  the Navier case is the end-to-end check of the slip coefficient `0.5 / sqrt(d (d + lambda))` (decision 46: the profile
  is a discrete steady state; the rate form misses `1e-6` by about `8e-4`). Rejects: a free solid's stick term in `E`
  with its column left out of `E^T` (momentum not conserved: the box in the liquid block fails).

### Return every viscosity error and stop on cancel
- [ ] **33.** **Kind:** integration. **Review:** Opus: (1) one case per value? (2) every output untouched and the mark 0
  on each? **Needs:** 30. **Touches:** `tests/viscosity/errors.test.cc`, the `_cpu.cc` files the cases need. **Brief:**
  Section 7 "Each error", "Cancel", `SlipLengthSpanWrongSizeOrNegative_IsBadInput`, `CancelWithCoupling`; each
  `kInternalFault` through a private form. Scenes: the channel n 16 and pressure's `BuildCoupledScenes()`. Rejects: a
  cancel read only between outer iterations.

### Solve viscosity and pressure together on the GPU
- [ ] **34.** **Kind:** device. **Review:** Opus after the CUDA check: (1) does the CPU receive one small record per
  outer iteration? (2) is `cancel_requested` read before each inner solve? **Needs:** 23, 33. **Touches:** device files
  for `velocity_solve` (with `kVelocitySolveStackBytes`) and `solve_viscosity_and_pressure` (with
  `kJointSolveStackBytes`), `viscosity_stack_gpu.h`. **Brief:** Section 6. Until Task 35, the GPU joint solve given
  equations with sealed blobs, blocking faces or free solid pushes, or a nonempty `material_faces` or `free_solids`,
  returns `kRunOnCallFailed` before any launch, every output untouched and the mark 0 (as pressure's unbuilt batched GPU
  passes, pressure ledger Ruling 119). GPU tests for the joint solve without coupling, and one for that return.

**CUDA check** (device).

### Couple the extra terms on the GPU
- [ ] **35.** **Kind:** device. **Review:** Opus after the CUDA check: (1) are the 6 x 6 blocks and the per-solid sums
  in block order? (2) do the rate point and pass halves copy and loop over the near faces, free solids and solid point
  coefficients? **Needs:** 34. **Touches:** device files for `velocity_solve` and `solve_viscosity_and_pressure`,
  `rate_points_gpu.{h,cu}`, `viscosity_passes_gpu.{h,cu}` (the Task 27 inputs), device files for `viscous_push` (with
  `kViscousPushStackBytes`), `viscosity_stack_gpu.h`, and the GPU tests of each. **Brief:** Section 6. Remove Task 34's
  `kRunOnCallFailed` return. GPU tests for blobs, near faces, free solids, the solid point coefficients and the push.

**CUDA check** (device).

### Test two viscosities, sticking, energy, the surface and rest
- [ ] **36.** **Kind:** numerics. **Review:** Opus: (1) are the analytic values the design's, both layouts? **Needs:**
  29. **Touches:** `tests/viscosity/analytic_scenes.test.cc`. **Brief:** Section 7 analytic tests not yet landed (each
  under 5 s): "Linear shear, two viscosities" (`ShearChannelSettings` with `kSameSize`, n 16 and 32, ratios 1, 10, 1000,
  dt 0.005 and 0.0025, one step each from the steady profile, as `main`; the size change is Task 40); "Planar extension,
  two viscosities" (`PlanarExtensionSettings` with `kSameSize`, the same cases); "Energy balance" (the channel n 16,
  ratio 1, top at 1 m/s from rest, one step of 0.005 s); "Free surface, stretched layer" (16 x 2 x 16 cells of 1/16 m
  over `[0, 1] x [0, 1/8] x [0, 1]`, liquid to z 0.53, 1000 kg/m3, viscosity 1, `a` 0.1 1/s, no gravity, the domain box
  closed but at the top, slip length +infinity, the X faces at x 0 and 1 given (both arrays) at `u_x = a x`, one step of
  0.005 s: surface cell pressure `-2 mu a = -0.2` Pa); "Syrup at rest" (`SyrupColumnSettings`, dt 0.005, 20 steps);
  "Sticks to solids" (the channel n 16 both layouts, top a driven `FlatSolid`, 10 steps);
  `RatePointsPerRange_SameBytesAsWholeGrid`. Rejects: the stretch divisor on the filled volume (misses `-2 mu a`).

### Lift the exclusion for an inclined solid
- [ ] **37.** **Kind:** numerics. **Review:** Opus: (1) is the target 10 % of 2 Pa met, or the test known open with the
  numbers? **Needs:** 32, 36. **Touches:** `viscosity_capability.cc`, `rate_point_steps.h`,
  `tests/viscosity/inclined_solid.test.cc`, `testing/viscosity_scenes.{h,cc}`, `docs/known-open-physics.md` (on a miss).
  **Brief:** 5.7 test `kInclinedSolidNotSupported` with its scene (domain `[0, 1] x [0, 1/8] x [0, 1]` m, 32 x 4 x 32
  cells, 10 steps, the measured middle box of the upper plate; under 5 s), decision 41. The upper boxes ascend in solid
  index along `t`; a rate point beside two boxes takes the nearest, the lower index on a tie (5.7); the test prints the
  three boxes' sum over the liquid-covered part of the plate in the domain (0.1443 m2) beside the middle box's. The
  domain box closes the x and y sides (slip length +infinity); the X faces of the x sides between the plates are given
  (both arrays) at the linear profile (design 5.7). The test comment names the mixed cells: those beside a y side or an
  x side and a plate, whose fitted solid point is the plate's (the domain box has slip length +infinity), and those
  across a seam of the upper boxes (the nearest box, the lower index on a tie; decision 46). Delete the line in the
  commit that makes the test pass. Rejects: the plates' normal taken from the nearest axis; the covered centre used as
  the solid point in a mixed cell.

### Lift the exclusion for solids through cells
- [ ] **38.** **Kind:** numerics. **Review:** Opus: (1) does each of the three plates meet 5 % of `1 / z_w` Pa, or land
  known open with its numbers? (2) do the crossed cells take fitted points, with the plate's solid point and no face
  inside the plate? **Needs:** 37. **Touches:** `viscosity_capability.cc`, `rate_point_steps.h`,
  `tests/viscosity/driven_solid.test.cc`, `testing/viscosity_scenes.{h,cc}`, `docs/known-open-physics.md` (on a miss).
  **Brief:** 5.7 test `kSolidThroughCellsNotSupported` with its scene, decision 46 (owner W1, W3, W4): the channel n 32,
  2 x 2 x 32 cells, the plate a driven box from `z_w` in place of the top `FlatSolid`, the base box fixed, three runs at
  `z_w` 0.53, 0.51 and 0.515625 (0.96, 0.32 and 0.5 of a cell into cell 16), each face started at `u_x = min(z, z_w) /
  z_w`, the end X faces below the plate given (both arrays) at that profile, 10 steps of 0.005 s, the plate's and the
  base box's push over the area 1/256 m2 against `1 / z_w` Pa (about 4.0 %, 0.8 % and 1.5 % low by the investigation's
  model); under 1 s each. The cells the plate crosses take fitted points through the plate's solid point. Also a
  build-only run: 20 seeded `ShearChannelSettings` `kSameSize` n 32 channels, each with one fixed axis-aligned box of
  random size (1.5 to 4 cells a side) and place off the cell planes, added in the test: `BuildRatePoints` succeeds (no
  `kTooFewNearbyFaces`, no `kNotFinite`). This task adds `ShearChannelSettings::plate` (`kFlatSolid` at z 1, the
  default, or `kDrivenBox` with its bottom z, running past both x ends, both y sides and the domain top). Fixed and
  driven solids take one path (contact gives the velocity), so one flag covers both: delete its line in the commit in
  which all three plates meet 5 % and the build-only run passes. A miss leaves the flag (off-plane fixed and driven
  solids stay rejected), lands each missed run known open with its numbers, and the module goes on. Rejects: an edge
  point beside a crossed cell (the plate at 0.51 then gets no push).

### Test round solids in syrup
- [ ] **39.** **Kind:** numerics. **Review:** Opus: (1) is each scene the size below, and each value that depends on the
  size derived for it? (2) on a missed Task 37 or 38, is each missed test known open with its numbers? (3) does the
  sphere's balance subtract the hydrostatic push? **Needs:** 37, 38. **Touches:**
  `tests/viscosity/round_solid_scenes.test.cc`, `testing/viscosity_scenes.{h,cc}`, `docs/known-open-physics.md` (on a
  miss). **Brief:** Ruling 24; decision 33 as amended; Rulings 32, 33; section 7. These read fitted points at round
  solid surfaces; the cylinder is a driven round solid, so it needs both lifts (Task 37, inclined; Task 38, driven
  through cells). If Task 37 or Task 38 landed known open, a test here that misses its target lands known open with its
  measured numbers and the module goes on. Poses held. The test comments name the mixed cells (decision 46): the
  cylinder's cells in the bottom and top layers touch the domain box's closed end too, and their fitted solid point is
  the cylinder's (the domain box has slip length +infinity); cells at the square's corners hold only the two fixed
  boxes, on the cell planes (0.1 m with w 0.005 m is on them within `kSolidPlaneTolerance`, Task 14a's case), so they
  take edge points and rule (a) by the face the pair meets (review 5, M2). The test first runs Task 13's plane rule and
  `CheckSolidFacesClosed` on the fixed boxes. `LiquidForce, RotatingCylinder_TorquePerLength`: domain `[-0.1, 0.1]^2 x
  [0, 0.05]` m, w 0.005 (40 x 40 x 10 cells; the flow does not vary along z, so half the design's height), the cylinder
  centred at (0, 0, 0.025), half height 0.06 (through both ends); four fixed boxes 0.05 m thick, slip length 0, all z in
  `[-0.05, 0.1]`: at x in `[0.1, 0.15]` and `[-0.15, -0.1]` with y in `[-0.15, 0.15]` (past the corners), and at y in
  `[0.1, 0.15]` and `[-0.15, -0.1]` with x in `[-0.1, 0.1]`; the domain box closed at the bottom and top only, slip
  length +infinity; dt 0.01, 10 steps; expected turning push / dt, z, `-0.0418879 x 0.05 = -2.094395e-3` N m (the steady
  square between 1.795e-3 and 2.094e-3) within 10 % (about 38 s). The design's 0.1 m height is a GPU-run item.
  `LiquidForce, SettlingSphere_BalancesNetWeight`: closed box 0.08 m (the domain box, slip length 0), the sphere's
  centre at its middle, w 0.005 (16^3 = 4,096 cells, the sphere 4 cells across), dt 0.004, 20 steps (0.08 s, as the
  design run), mean over steps 10 to 20: drag = the pressure push less the push of the hydrostatic field `1000 g (0.08 -
  z)` at the equation cells, both summed in the test over the sphere's `FreeSolidPush` entries, plus the viscous push, z
  = net weight 4.1092e-3 N within 2 % (pressure plus viscous alone is `m g` = 4.5202e-2 N), and the speed at most
  `U_Stokes` (the box sides only slow it); the lower bound `U_Stokes / 1.4` and the design size (box 0.2 m, w 0.004, dt
  0.002, 40 steps) are GPU-run items (about 37 s). Rejects: the solved pressure's push compared with the net weight (the
  hydrostatic part left in: eleven times too large).

### Lift the exclusion at a size change
- [ ] **40.** **Kind:** numerics. **Review:** Opus: (1) both cases within 10 %, sideways within 1 %? **Needs:** 38.
  **Touches:** `viscosity_capability.cc`, `rate_point_steps.h`, `tests/viscosity/size_change.test.cc`,
  `tests/viscosity/analytic_scenes.test.cc`, `docs/known-open-physics.md` (on a miss). **Brief:** 5.7 test
  `kSizeChangeNotSupported`: `ShearChannelSettings` and `PlanarExtensionSettings` with `kSizeChange`, n 16 and 32,
  ratios 1, 10, 1000, dt 0.005 and 0.0025, one step each from the steady profile (under 5 s). Also the size-change forms
  of "Energy balance", "Free surface, stretched layer" and "Syrup at rest" (section 7 note), known open with the lift on
  a miss. Rejects: the fitted point's weight from the big cell's quarter only.

**CUDA check** (group: Tasks 37 to 40).

### Run the viscosity scenes on the GPU and repeat a run
- [ ] **41.** **Kind:** device. **Review:** Opus after the CUDA check: (1) is every section 7 test listed for the
  owner's run, with each design size that the CPU tests do not reach? **Needs:** 35, 39, 40. **Touches:**
  `tests/viscosity/viscosity_scenes_on_gpu.test.cc`, `tests/viscosity/repeat_runs_on_gpu.test.cc`,
  `tests/viscosity/syrup_sizing_on_gpu.test.cc`. **Brief:** Section 7 "GPU": the repeat run, the list by face, the syrup
  sizing at 2.5 mm and at 1.25 mm with 5 ms (prints counts, seconds, bytes); the design sizes of Tasks 32 and 39
  (`CubeSettlingInSyrup` and `NearWallCorrectedStokes` at w 0.0025 in the 0.12 x 0.12 x 0.2 m box with the bound `[0.7,
  1.2] x 0.02405`, `SettlingSphere` at box 0.2 m and w 0.004 with the lower speed bound, `RotatingCylinder` at 0.1 m
  height).

**CUDA check** (device).

### Compare with the values main's viscosity tests expect
- [ ] **42.** **Kind:** integration. **Review:** Sonnet, scoped to: each value read by `git show main:<path>`, rotated.
  **Needs:** 36. **Touches:** `tests/viscosity/viscosity_main_comparison.test.cc`,
  `testing/viscosity_main_comparison_cases.h`. **Brief:** Section 7 "Comparison with `main`":
  `ExpectPlanarExtensionTraction`, `ExpectMovingWallCouetteTraction`, same-size fixtures only.

### Record viscosity as built, compiled for the GPU and not run
- [ ] **43.** **Kind:** mechanical. **Review:** Opus final review split by area (operator part, joint part, tests).
  **Needs:** all. **Touches:** comments of the folder, design 06 section 12, `docs/gpu-runs.md`,
  `docs/known-open-physics.md`. **Brief:** Reread each file three or more tasks change (`rate_points_cpu.cc`,
  `rate_point_steps.h`, `solve_viscosity_and_pressure_cpu.cc`, `velocity_solve_cpu.cc`) as a C++ programmer new to
  fluids; comments only, each fix a new commit. Design 06 section 12: as built, every Plan decision, the measured counts
  and seconds. `docs/gpu-runs.md`: viscosity "compiled, not run", and each design size the CPU tests do not reach (Tasks
  32, 39) with its `dt` and steps. `docs/known-open-physics.md`: `kSolveInBatchesNotSupported` and any lift or test that
  missed. Then run the last command:

  ```bash
  env -u VIRTUAL_ENV uv run python tools/check_commit.py --speed full && git push origin rebuild; echo "exit $?"
  ```

## For later modules (not tasks of this plan)

- **Guided free solids (A59, decision 45):** `allowed_motions`, the m x m block and the three guided-solid tests of
  section 7: the solids group.
- **The batched layout (decision 40):** its section 7 tests, after pressure's batched GPU passes run.
- **A better outer direction (decision 36):** chosen on the counts the scene tests print; P43-m2 with it.
- **Solids' conversion into the records (design 08 decision 24)**, the tilted-layer tests and **a moving pose in
  multi-step free-solid scenes (Ruling 33):** the solids plan.

## Coverage: every section 7 test of design 06 and its task

| Task | Tests |
|---|---|
| 2, 6, 12 | `viscosity-pressure-include`; stable codes; the three `BuildViscosityBuffers` tests of Task 12 |
| 7, 8 | weights, `ComputeViscousEffectPerStep, MatchesDefinition`; the six A57 tests |
| 10, 11 | fitted change, exact reference; each exclusion (four), flags of 5.7, the solid-plane test, the thin solid |
| 14a | edge rules, hand cases |
| 15 | rigid translation and rotation (stretch); material sets; stretch points match pressure; the sign test |
| 16 | linear shear (rates); `NavierSlipForce_IsMuAUOverHPlusLambda` |
| 17, 18 | rigid motion (every rate point); `RatePointsOrderedBy...`; symmetric, never negative; power lost |
| 21, 22, 23 | shear wave decay; `ToViscosityFailure`; nearly inviscid; rigid rotation; `OuterCountProbe` |
| 25, 27, 28 | `CouplingAbsent_...`; `RigidTrans...`, `RigidRotationWithBox_...`, `LayerInterface_...`; `Symmetric...` |
| 29 | `BlockingVelocityIs...EquationAccepted`, `CouplingSpansWrongSize_...`, two `ResponseIsLinear`, two `Nearly...` |
| 30, 31 | `FreeBox_PressurePlus...`, `ViscousPushOnSolids_...`; the seven coupled scenes; `SpringyLayerDragged...` |
| 32 | cube settling (two), neutral cube in shear, floating box, box in a liquid block; `ShearedPlate`; Couette (3) |
| 33 | each error; cancel; `SlipLengthSpanWrongSizeOrNegative_IsBadInput`; `CancelWithCoupling_...` |
| 36 | two viscosities; planar extension; energy; free surface; syrup at rest; sticks to solids; `RatePointsPerRange` |
| 37, 38, 40 | the three lifting tests of 5.7; 40 also energy, free surface and syrup at rest at a size change |
| 39 | `RotatingCylinder_TorquePerLength`, `SettlingSphere_BalancesNetWeight` |
| 19, 20, 34, 35, 41, 42 | GPU tests; comparison with `main` |
| later | tilted-layer tests (solids); A59 tests (solids group); batched tests (decision 40); a moving pose (solids) |
