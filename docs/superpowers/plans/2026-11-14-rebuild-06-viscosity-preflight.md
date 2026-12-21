# Viscosity (module 6): pre-flight against the code as built

Date: 2026-12-21. Checked: design 06 (1,270 lines) and plan 06 (2,252 lines, dated 2026-11-14) against the
`rebuild` branch at `c4f976ff` (= origin/rebuild), in `../FluidiTy-rebuild`. Rules used: that checkout's
`AGENTS.md` and `docs/glossary.md`, `00-how-to-write-a-module-plan.md`, design 05 section 12 "As built
(2026-12-14)", the pressure ledger (Rulings 1 to 119) and the viscosity start prompt.

Line numbers: `D:n` is design 06, `P:n` is plan 06. Code paths are relative to `../FluidiTy-rebuild/`.

Kinds: (a) coordinator ruling, (b) design change (section named), (c) owner question (section 4).

## 1. Verdict

**Rewrite the plan whole**, as pressure's was (pressure Ruling 10). Patching would touch nearly every task:

- Every path is wrong: `native/fluidity/` appears 51 times; the code is in `src/fluidity/`, tests in
  `tests/<module>/`, helpers in `src/fluidity/<module>/testing/`.
- Test names (`*_test.cc`), tiers, test libraries, gate output, the GPU line of a commit body and the method
  paper's file are all stale (F1 to F8).
- The plan has 2,252 lines against the 500 to 900 lines of rule 10. It is full of dated "Amended" paragraphs and
  struck text. Tasks have no `Brief:`, `Review:`, `Needs:` or `Touches:` (rules 5a and 6). There are no
  definition tasks (rule 4a).
- Two tasks use practices that are now forbidden: Task 25 builds `main` (`git archive`, P:1999) and Task 29
  folds fixes with `--fixup` and `--autosquash` (P:2239). P:42 forbids every push; P:80 allows rewriting history.
- Whole tasks depend on modules that are not built (solids, materials, step) or on pressure work that was deferred
  (the batched GPU layout, Ruling 119; guided free solids, Ruling 9). The owner's answers to Q2 to Q4 decide
  whether about ten tasks exist at all.

The design is sound in its method (section 5) and its test values (section 7). It needs targeted changes:
sections 3, 4, 6, 7, 9 and 11 (findings F11 to F24). Apply them before the plan is rewritten, so that the plan
cites one current design.

## 2. Findings

### Area A: working rules (all kind a)

**F1. Paths.** P: 51 lines name `native/fluidity/...`.
Code: `src/fluidity/{base,contact,grid,particles,pressure,transfer}`; the root `CMakeLists.txt:76-83` adds each
module with `add_subdirectory(src/fluidity/<module>)` and `tests/CMakeLists.txt:3-8` adds `tests/<module>`.
Fix: the module goes in `src/fluidity/viscosity/`; functional tests go in `tests/viscosity/`; Task 3 adds both
`add_subdirectory` lines. Headers are listed with `fluidity_add_headers` (`cmake/fluidity_targets.cmake:84`) and
GPU sources with `fluidity_add_gpu_sources` (`:118`), as pressure does.

**F2. Test files, names and tiers.** P:96 says "`*_test.cc` beside the code".
Code: `AGENTS.md` names unit tests `<header>[.<topic>][.gpu|.no_gpu].test.cc` beside the header, GPU compile
tests `.gpu_compile.test.cu`, functional tests `tests/<module>/<what>.test.cc`. `fluidity_add_test` needs
`LABEL cpu|gpu|no_gpu` and `TIER unit|functional` (`cmake/fluidity_targets.cmake:140-179`).
Fix: unit tests at most 50 ms each in debug (the gate fails above 200 ms). The project's whole unit run stays at
5 to 10 s, so every scene of more than a few cells is functional. A functional test program takes at most 60 s in
release. The plan gives every functional size as numbers (rule 5a).

**F3. Test support libraries.** P:75, P:178, P:327, P:334 link `fluidity_base_test_support`; P:214 and P:692 link
`fluidity_pressure_test_scenes`. Neither exists.
Code: `fluidity_base_testing` (`base/testing/base_support.h`), `fluidity_grid_testing`,
`fluidity_pressure_test_support` (`pressure/testing/pressure_scenes.h`, `snow_layer_scene.h`,
`sealed_gas_box_scene.h`, `coupled_scenes.h`, `coupling_scene_steps.h`).
Fix (pressure Ruling 4): the module's own library `fluidity_viscosity_test_support` in
`src/fluidity/viscosity/testing/`, file `viscosity_scenes.{h,cc}` (not `viscosity_test_scenes.*`, P:692). It
links `fluidity_pressure_test_support` and `fluidity_base_testing`.

**F4. Gate and commit body.** P:1050, P:1752, P:1792, P:1988, P:2203 write the body line `CUDA: compiled, not run`.
Code: `AGENTS.md` uses `GPU: compiled, not run`; the gate has nine steps. After Task 0 the commit speed prints
`DEFERRED cuda`, and the coordinator runs the one-architecture CUDA step at the "CUDA check" lines (section 5).
Fix: device tasks end "implementer commits; coordinator's CUDA check; then review". Briefs say: "the commit gate
defers CUDA; your GPU code compiles once, at the coordinator's CUDA check, before review".

**F5. Git rules.** P:42 "Never `git push`"; P:80 "History on `rebuild` may be rewritten"; P:83 a note model
`claude-fable-5-2`; P:2239 `git commit --fixup` and `git rebase --autosquash`.
Fix: no rewriting. A fix is a new commit. The last task runs `--speed full` and pushes `rebuild` in the same
command, with the exit code checked. Notes go through `tools/add_session_note.py --session <link> --models "a, b"`.
No trailer and no model name in a commit message.

**F6. Comparison with the proof of concept.** P:1999 extracts `main` with `git archive` and builds it.
Fix (pressure Ruling 16): read the values that `main`'s own tests expect, with `git show main:<path>` in the
planning checkout (read-only), and assert them in the rebuild's tests. Never build or check out `main`.
The task is comparison-only: no separate review (rule 6).

**F7. Method paper.** P:249, P:292, P:434, P:1197, P:1516, P:1580, P:1894 name
`docs/method-paper/sections/viscosity.typ`.
Code: the paper is one file, `docs/method-paper/fluidity-method.typ`, with figures in
`docs/method-paper/figures/<module>_*.typ`.
Fix: the viscosity section goes in `fluidity-method.typ`; its figures are `figures/viscosity_*.typ`.

**F8. Known-open tests.** P:186 describes a `known_open` label in another form.
Code (pressure Ruling 5): the test is `DISABLED_<Name>_KnownOpen`, run by a ctest entry with `WILL_FAIL TRUE` and
`LABELS "cpu;viscosity;functional;known_open"` in `tests/viscosity/CMakeLists.txt`, plus one paragraph in
`docs/known-open-physics.md` with the measured numbers (see the pressure entries there).
Fix: the plan uses this form wherever a target is not met (the exclusion lifts, Q7).

**F9. C++ standards.** The design and plan assume one standard.
Code: `AGENTS.md`: host C++23, device C++20. `std::expected` is host only. A header marked
`FLUIDITY_CPU_AND_GPU` stays C++20. CI's macOS libc++ lacks some C++23 library parts (`std::ranges::iota`,
Task 0 e).
Fix: the shared formula headers (`deformation_rate.h` and the `_steps.h` files) are C++20 with no `std::expected`;
the host entry points return `std::expected<..., ViscosityFailure>`. Briefs repeat the MSVC traps: shadowing
(C4456 to C4459, lambda init-captures included), `std::vector` range insert, assign or constructors with
exceptions off (C4530), and 64-to-32-bit narrowing (C4244, C4267).

**F10. Plan form.** Rule 10 gives 500 to 900 lines and no task over about 60 lines; the plan has 2,252 lines.
Fix: rewrite as pressure's plan (`2026-11-14-rebuild-05-pressure.md`): `### Task N: <commit subject>`, then one
checkbox line with `Kind`, `Review` (Opus with numbered questions, or Sonnet), `Needs`, `Touches`, `Brief`. Global
constraints at the top, written once. Revisions go to `<plan>-revisions.md`.

### Area B: the contract against the code

**F11. Error codes.** D:76-104 lists 15 values with `kOutOfMemory` last. There is no `kInternalFault`, no
`kWrongStageOrder` and, by an older plan decision (D:84), no `kWrongGridVersion`.
Code: plan rule 8a (owner A106) requires `kInternalFault` (stable name `internal_fault`), and
`BufferError::kSizeMismatch` maps to it. Pressure Ruling 1 put `kInternalFault` just before `kOutOfMemory`
(`pressure/pressure_error.h`). Every input viscosity reads carries a validity mark whose stale reader fails
`kWrongStageOrder` in pressure (Rulings 2 and 18).
Fix: add `kWrongStageOrder` (before the exclusions) and `kInternalFault` (just before `kOutOfMemory`). The
grid-version case is Q8. Kind (b), section 3 `viscosity_error.h` and section 11 (new decision).

**F12. Validity marks of the inputs.** The design checks grid versions only.
Code: `pressure/geometry_snapshot.h` (`step_try`, `arrays_step_try`; readers must check them),
`PressureEquations::step_try` and `build_number` (`pressure/pressure_equations.h`), `CellsFromParticles::step_try`
(`transfer`).
Fix: `BuildViscositySamples` and `SolveViscosityAndPressure` fail `kWrongStageOrder` when the geometry, the
equations and the cell amounts do not carry the same step try, or the equations are not the build their buffers
hold. A test per input. Kind (b), section 3, comments of both functions.

**F13. Pressure failures inside viscosity.** The joint solve calls pressure's pieces
(`ComputeFaceInertia`, `ComputeFlowImbalance`, `CheckFlowImbalance`, the pieces of `coupled_solve_pieces.h`). They
return `PressureFailure` with 19 values (`pressure/pressure_error.h`). The design maps only some of them.
Fix: one total table in the design, then one private function `ToViscosityFailure(PressureFailure)` with a test
per value. Proposed: `kNotConverged` to `kPressureSolveDidNotConverge`; `kCancelled` to `kCancelled`;
`kRunOnCallFailed` to `kRunOnCallFailed`; `kNotFinite` to `kNotFinite`; `kWrongStageOrder` to `kWrongStageOrder`;
`kWrongGridVersion` per Q8; `kBadInput` to `kBadInput`; `kOutOfMemory` to `kOutOfMemory`; every value that the
inputs cannot reach once viscosity has checked them (for example `kParticlesNotGrouped`,
`kEquationsNotPositive` on equations that `BuildPressureEquations` accepted) to `kInternalFault`. The face and
cell indexes carry over. Kind (b), section 3 (`viscosity_error.h`) and section 5 step 12.

**F14. Where the solve writes.** D:300-330: `SolveViscosityAndPressure(inputs, settings, cancel, buffers,
velocity_after_pressure, cell_pressure, coupling_arrays = {})`, with `SolvedCouplingArrays` holding four spans.
Code: `pressure/pressure_solve.h:87` `SolvedArrays{pressure*, velocity_after_pressure*,
blocking_material_velocity_after_pressure, sealed_gas_pressure, step_try}`; `SolvePressure` takes
`SolvedArrays&` (pressure Ruling 20) and sets the mark on success. `transfer/grid_snapshot.h:214`
(`SaveGridAfterPressure`) and the step read these arrays.
Fix: `SolveViscosityAndPressure(inputs, settings, cancel, buffers, pressure::SolvedArrays& outputs,
ViscousCouplingArrays extra = {})`, where `ViscousCouplingArrays` keeps only the two spans pressure lacks
(`material_face_velocity_after_solve`, `free_solid_motion`). The step then reads one output type whatever solve
ran. Q5 asks the owner. Kind (c), then (b) section 3.

**F15. Nearby faces.** D:420 says "at most `kMaxNearbyFaces` (76)".
Code: `grid/weight_curve.h` `kMaxNearbyFaces = 216`; `grid/nearby_face_weights.h:333` `FindNearbyFaces` returns a
`NearbyFaceList` of 888 bytes (window -1.5 h < x <= 1.5 h, size levels one up and one down). 76 is an example.
Fix: correct D:420. A GPU thread that holds a `NearbyFaceList` has a stack frame of at least 888 bytes: the
memory estimate gets a `MemoryWhere::kDriverStack` entry measured from the compiler's report, as pressure's
(`pressure/pressure_memory_estimate.h:188`, `pressure/pressure_stack_gpu.h`). Kind (b), sections 3
(`BuildViscosityMemoryEstimate`), 4 and 6.

**F16. Solids and materials types do not exist.** D:279, D:283, D:468-476, D:494 consume
`solids::ViscousMaterialFace`, `FreeSolidForViscousSolve`, `FreeSolidMotion`, `AllowedMotions`,
`ViscousPushOnSolid`, `SolidsTry::slip_length()` and `materials::MaterialTable`.
Code: no `solids`, `materials`, `gas` or `step` folder; all come after viscosity (designs 07, 08, 09,
10). Plan rule 7: tests call the module with hand-built inputs; do not stub other modules.
Pressure's precedent: it declared its own records (`pressure/pressure_equation_types.h`: `FreeSolidPush` 56 B,
`FreeSolidInertia`, `BlockingMaterialFace`, `SealedGasBlob`), and solids will convert into them.
Fix: Q2. If the coupled solids terms stay, viscosity declares its own records in
`viscosity/viscous_solid_types.h` (material face unknown, free solid unknown, viscous push on a solid), built from
pressure's records where they overlap. `ingredient_viscosity` stays a `std::span<const double>` (Pa s, one per
ingredient); `solid_slip_length` stays a span. Kind (c), then (b) sections 3, 4 and 9.

**F17. Guided free solids (A59).** D section 5 step on generalized velocities `J q` (an m x m block per solid,
`AllowedMotions`).
Code: pressure Ruling 9 deferred guided solids to the solids group. `CoupledVelocities::free_solid_motion` holds 6
numbers per free solid, unguided (`pressure/coupled_solve_pieces.h`); `pressure/free_solid_guide_math.h` holds the
six axis columns only; the guided group and `column_count` are not built.
Fix: Q3. Recommended: viscosity also solves free solids with six free motions, and A59 moves to the solids group.
Kind (c), then (b) sections 3, 5 and 11.

**F18. Batched layout.** D:202, D:221, D:257, D:823-836 and decision 10 (D:1128): the batched layout keeps the
per-place, per-point and per-coefficient arrays in CPU memory and runs every pass in sweeps. Plan Tasks 26, 27,
27a, 28.
Code: design 05 section 12 known-open, Ruling 119 (owner, 2026-12-14): on a batched GPU buffer set every pressure
pass returns `kRunOnCallFailed` but the copies and `FindMaterialBoundaries`. Pressure's batched CPU pieces exist;
only `CheckFlowImbalance` runs in sweeps (Rulings 112 to 114). Pressure measured the batched CPU form about 50
times slower than one piece (P81-time).
Fix: Q4. Task 28 cannot be built under any answer. Kind (c), then (b) sections 3, 5, 6, 7 and 11.

**F19. Sign of the stretch invariant.** D:529 compares the stretch points with the flow imbalance.
Code: `pressure/flow_imbalance.h:190` `ComputeFlowImbalance` is inflow minus outflow, so it equals minus the open
volume times the sum of the stretch rates (pressure P38-plan, pressure Ruling 47: it sums every face piece,
open area times velocity plus `solid_volume_rate`).
Fix: write the sign in D:529 and in the test: `flow_imbalance[c] == -open_volume[c] x sum of stretch rates of c`,
to round-off, on a random velocity that keeps the given velocity at face pieces that are not connections
(P38-plan, row D:851). A test that compares absolute values accepts the wrong sign. Kind (b), sections 5 and 7.

**F20. The solid's share of a stretch rate.** `rate_from_solids` (section 3, `DeformationRateSample`) must use the
same `solid_volume_rate` that pressure's flow imbalance adds (Ruling 47). Otherwise a still liquid beside a moving
solid shows a stretch that pressure does not see.
Fix: section 5 step 2 names `FacePieceGeometry::solid_volume_rate` (`pressure/geometry_types.h`) as the source; the
test of F19 also runs with a driven solid. Kind (b), section 5.

**F21. Zero diagonal under a connection scale (pressure P43-m2).** Design 05 section 12: only rung 0 is checked
for a zero diagonal when a `connection_scale` is passed to `ComputeOwnWeight`; no caller passes one yet.
The viscous joint solve is the first caller.
Fix: rule 7: a change to an earlier module is its own task, placed first, with pressure's tests extended:
"Check every rung for a zero diagonal under a connection scale" (Kind numerics, Touches
`src/fluidity/pressure/coupled_solve_pieces.*` and its test). Kind (a).

**F22. Allocation per call.** Pressure Ruling 95: no GPU allocation per call; every working array is built once
by the buffers.
Fix: the outer loop's kept responses (`kept_response_count`, D:249) and every inner vector are arrays of
`ViscosityBuffers`; a test runs the solve twice on one buffer set with a `RunMemory` holding exactly the estimate.
Kind (a).

**F23. Cell amounts.** Section 5 step 1 mixes viscosities by volume fraction.
Code: `CellsFromParticles::ingredient_volume` is indexed `cell place x ingredient_count + ingredient` and holds the
fraction times the current volume; `current_volume` may be 0; "no border is loaded" in transfer.
Fix: the brief states the fraction as `ingredient_volume / current_volume` and the rule for a cell with zero
current volume (no viscosity, the cell has no liquid). The whole grid is one piece (one piece only, if Q4 A), so
the border is not an issue. Kind (a).

**F24. One header for many tasks.** Section 3 puts buffers, the capability check, the point build, the solve, the
power lost, the snapshot and the memory estimate in one header, `solve_viscosity_and_pressure.h`. Seven plan tasks
would edit it.
Code: pressure split its contract by stage (Ruling 15: device-shared types apart from host functions;
`pressure_buffers.h`, `pressure_solve.h`, `flow_imbalance.h`, `pressure_memory_estimate.h`).
Fix: split into `viscosity_buffers.h` (settings, `BuildViscosityBuffers`, `FindSolveBatches` only if Q4 keeps
batches), `viscosity_capability.h` (`ViscositySceneSummary`, `CheckViscosityCanRun`),
`viscosity_points.h` (`ViscosityInputs`, `BuildViscosityPoints`, the snapshot and its reader),
`solve_viscosity_and_pressure.h` (settings, result, the solve, `ComputePowerLostToViscosity`) and
`viscosity_memory_estimate.h`. The names in it follow Q1. Kind (b), section 3.

### Area C: words (kind a, except the rename of "samples", Q1)

**F25. "Samples".** 149 uses in the design, 198 in the plan, and in public names: `kMaxFacesPerSample`,
`SampleKind`, `DeformationRateSample`, `sample_weight`, `BuildViscositySamples`, `ViscositySamplesSnapshot`,
`ReadViscositySamples`, test names `...SamplesPerRange...`. Pressure's precedent: `CurvatureSamples` became
`DistancesAtCurvaturePoints`, glossary row "curvature points" (pressure Ruling 6). The glossary records
`sample_weight` as an owner-decided word, so Q1 asks the owner. The built name `contact::SolidVelocitySample`
(`contact/solid_shapes.h:848`) and `ComputeSolidVelocitySample` (`:886`) stay: they are another module's names.

**F26. Other forbidden words.** Each listed use and its replacement. Old-code quotations in section 2 and
section 10 may keep a quoted name between backticks, but no new text uses these words.

| Word | Where | Replacement |
|---|---|---|
| refuse (4) | D:452, D:457, D:605, D:1137 | "reject", "fail with" |
| band (7 + 3) | D:277, D:631, D:651, D:655, D:1172, D:1176, D:1268; plan 3 | "material faces within reach of the liquid", "near faces" |
| tank (5 + 1) | D:39, D:45, D:47, D:530; P:834 | "domain box" (`kDomainBox`) |
| tile (2) | D:551, D:1247 | "cover each cell once" |
| slab (15 + 36) | design and plan test names `...Slab...` | "layer": `ViscousLiquidOnSpringyLayer_...`, `TiltedSpringyLayer_...` (pressure: `WaterOnSnowLayer_...`) |
| rows (27 + 28) | memory text; `BuffersRows_...`, `BatchedLayout_RowsSplitByWhere`, `...BlobRow...` | "entries" (`BufferEntries_...`); "arrays"; "blob entry" |
| margin (1 + 1) | D:901; P:1471 "10 % margin" | "allowance" |
| gap (plan 1) | P:1905 "mu U / gap" | "mu U / spacing" (the distance between the plates) |
| validate (2 + 1) | D:28, D:1183; P:1190 | "check" |
| defect (1) | D:1021 and the vocabulary table | "fault" |
| publish (4 + 2) | D:179, D:594 ("Publish:" step 12), D:759, D:981 | "write the outputs" |
| level (3 + 7) | "two-level" (P:749, P:752, P:928, P:1291), "z levels" | "two size levels"; "z layers". The built helper `BuildTwoLevelGrid` keeps its name |
| sample | see F25 | Q1 |

No `View` suffix was found. "kernel", "nudge", "family", "qualify", "provider", "rows" in code: none beyond the
table. Three words are allowed but should match the glossary: "traction" (9 + 4), "strain" (9 + 5) and
"impulse" (D:905, D:1035) appear mostly in old-code quotations and in section 9; check each against the glossary
row before it enters a comment.

### Area D: tests, references and proofs

**F27. Exact reference and Lean.** D:949: "Reference and proof pieces: none."
Pressure Ruling 3: an exact `fractions.Fraction` reference in `reference/<module>/`, standard library only, cases
in `tests/<module>/data/` (pressure: `reference/pressure/dense_cell_equations.py`,
`tests/pressure/data/dense_cell_equations_cases.txt`). The Lean project (`proofs/Fluidity/Merge.lean`,
`PressureEquations.lean`) proves ordering and merge claims; viscosity adds no merge rule.
Fix: Q6 for the reference. No Lean work. Kind (c).

**F28. Scene sizes.** Section 7 has long scenes: a 500-step run, a 24-case sweep, a 40-step settling, shear-wave
decay over many steps.
Fix: each scene in the rewritten plan states its grid, step count and expected release time, chosen under 60 s per
program; a scene that cannot fit is split into programs or cut, and the plan says which. The batched form, if
kept, is about 50 times slower (P81-time): its scenes use the smallest grid that has two batches. Kind (a).

**F29. Plausible wrong implementations.** Every numerics brief names what its tests would still accept, and adds
a case that rejects it. The design's values do not reject these by themselves:

| Formula or step | Wrong form the design's cases accept | Case that rejects it |
|---|---|---|
| Edge shear weight, harmonic mean of the four cells (31.968...) | arithmetic mean, when all four viscosities are equal | four different viscosities, one of them 0 |
| Mixture viscosity (7.50025) | mean by mass, when the densities are equal | two ingredients of different density |
| Stretch weight on the filled volume (2e-5) | the open volume, on a full cell | a half-filled cell |
| Distance to a solid face `d + lambda` | `d` alone, when every slip length is 0 | slip length 0.5 h |
| `rate_from_solids` | dropped, when the solid is still | a driven solid at 0.1 m/s |
| Divergence sign (F19) | the opposite sign, with absolute values | a signed comparison |
| Diagonal scaling of the velocity solve | an unscaled diagonal, on a uniform grid | two size levels |
| Given face folded into the right side | a wrong fold, when `velocity_before_pressure` is 0 | a given face at 0.2 m/s |
| Shear-wave factor `1/(1 + dt nu k_h^2)` | the continuous `exp(-nu k^2 t)`, over one short step | many steps, checked against the discrete factor |
| Torque on a rotating cylinder (4.18879e-3 N m) | force at the centre, on a centred cylinder | an off-centre cylinder |
| Viscous push summed per solid | sum in place order (not `ComputeTreeSum` in block order) | two thread orders, same bytes |

## 3. Conflict scan

### Pairs of tasks that share a file or an interface

Task numbers are the old plan's; section 5 gives the new numbers.

| Producer | Consumer | Shared file or interface | Conflict | Fix |
|---|---|---|---|---|
| 3 errors | every task | `viscosity_error.h` | the enum lacks `kWrongStageOrder`, `kInternalFault` (F11) | add both in Task 3, with Q8's answer |
| 3 build lines | every later task | `src/fluidity/viscosity/CMakeLists.txt`, `tests/viscosity/CMakeLists.txt` | every task appends | tasks run in order; no two in parallel touch it |
| 4 point types | 5 fit, 9-11 build, 13 GPU | `deformation_rate.h` | 5 adds the fit to the same header; GPU-shared (F9) | fit in `fitted_change.h`; both C++20 |
| 7 buffers | 9-15, 16, 17, 26-28 | `ViscosityBuffers`, estimate | the estimate has no stack entry (F15); batched entries (F18) | stack entry measured in the first device task; batched per Q4 |
| 7 buffers, 6 check, 9 build, 15 solve | each other | `solve_viscosity_and_pressure.h` | one header edited by seven tasks (F24) | split the header |
| 8 test scenes | 15b, 15d, 15g, 18, 19, 19a, 21-23 | `viscosity_scenes.h` | wrong library names (F3); each scene task appends | one scene per task, added in the task that first uses it |
| pressure `coupled_solve_pieces.h` | 15, 15a, 15c | given-term and blob forms | the given-term forms fail `kBadInput` on equations with sealed blobs; the joint solve must pick the blob forms | brief names which form at each step |
| pressure `ComputeOwnWeight(..., connection_scale)` | 15 | zero diagonal at rung > 0 (F21) | unchecked | pressure fix task first |
| pressure `SolvedArrays` | 15 (writes), step and transfer (read) | output type | design writes separate arguments (F14) | Q5 |
| pressure `CoupledVelocities` | 15c | free solid motion, 6 numbers | design wants `J q` (F17) | Q3 |
| pressure batched pieces | 26, 27, 27a, 28 | `SolveBatches` | GPU batched passes fail `kRunOnCallFailed` (Ruling 119) | Q4 |
| solids (not built) | 15c, 15e, 15f, 15g | material faces, free solids, push, slip length | types absent (F16) | Q2 |
| 1, 2 paper | 4, 9-12, 15 | `fluidity-method.typ`, glossary | wrong paper path (F7); "samples" (Q1) | one file; names after Q1 |
| 15e push | 24 GPU scenes, 15g scenes | `viscous_push_on_solids` | sum order (F29) | `ComputeTreeSum` in block order, tested in two thread orders |
| 12 power lost | 19 energy scene | `ComputePowerLostToViscosity` | none found | none |

### Each old task on its own

| Task | Self-consistency | Action |
|---|---|---|
| 1, 2 | paper path wrong (F7) | rewrite paths |
| 3 | no `kInternalFault`, `kWrongStageOrder` | F11 |
| 4 | "samples" names; shared header standard | Q1, F9 |
| 4a | consistent with D section 5.8 | keep |
| 5 | the set of faces the fit reads is not tested before it is built (rule 4a) | new definition task first |
| 6 | consistent | keep |
| 7 | "rows"; no stack entry; batched entries | F15, F18, F26 |
| 8 | wrong libraries; file name | F3 |
| 9 | "two-level"; sign of the invariant | F19, F26 |
| 10 | the edges that get a shear point are not tested before they are built | new definition task |
| 11 | "by-face view" (the suffix View) | call it "the list by face" |
| 12 | consistent | keep |
| 13 | body line "CUDA:" | F4 |
| 14, 15 | consistent with the design; P43-m2 | F21 |
| 15a, 15b | consistent | keep |
| 15c | guided motions; solids types | Q2, Q3 |
| 15d | "slab", "10 % margin" | F26 |
| 15e, 15f, 15g | solids types; slip length source | Q2 |
| 16 | lacks the stale-input and internal-fault cases | F11, F12, F13 |
| 17, 17a | body line | F4 |
| 18, 19, 19a | "samples per range" depends on batches; sizes | Q4, F28 |
| 21 | "gap" | F26 |
| 21-23 | each may not reach its target | Q7 |
| 24 | body line | F4 |
| 25 | builds `main` | F6 |
| 26-28 | batched; Task 28 cannot pass (Ruling 119) | Q4 |
| 29 | fixup and rebase; no push | F5 |

## 4. Questions for the owner

Each question stands on its own. The recommended option is first.

### Q1. What do we call the deformation-rate "samples"?

Design 06 calls the places where the solve measures a stretch or a shear rate "samples". "sample" is a forbidden
word. Pressure renamed its own samples "curvature points". The glossary lists `sample_weight` as one of your
decided words.

- **A (recommended). "Rate points".** `DeformationRatePoint`, `RatePointKind`, `point_weight`,
  `kMaxFacesPerRatePoint`, `BuildViscosityPoints`, `ViscosityPointsSnapshot`, `ReadViscosityPoints`, "the point
  pass and the face pass", glossary row "rate points". Matches "curvature points".
- B. Rename everything but keep `sample_weight` as decided.
- C. Keep "samples" everywhere in this module, as an exception to the list.

Preview of A: `struct DeformationRatePoint { RatePointKind kind; double point_weight; double rate_from_solids; ... };`

### Q2. Solids and materials are built after viscosity. What happens to the solid terms?

The design couples, in one solve, the velocity of material faces (snow, springy solids) and of free solids, and
returns the viscous push on every solid (A26, A27, A60), with a slip length per solid (A53). It reads these from
solids types that do not exist yet. Pressure, in the same position, declared its own records and let solids convert
into them later.

- **A (recommended). Viscosity declares its own input and output records now** (material face unknown, free solid
  unknown, viscous push on a solid, slip length per solid as a span), tested with hand-built inputs; solids converts
  into them when it is built. Every A26, A27, A53, A60 test stays in this module.
- B. Build the liquid-only solve now (fixed and driven solids, blocking materials and sealed gas as pressure has
  them), and move A26, A27, A53 and A60 to the solids module. About six tasks move.
- C. Wait: build viscosity after solids.

### Q3. Free solids with limited motions (A59)

The design solves a free solid through its allowed motions (`J q`, for example a hinge or a slider). Pressure
deferred guided solids to the solids group (its Ruling 9): its free solids always have six free motions.

- **A (recommended). Same as pressure: six free motions now; A59 moves to the solids group,** which adds guides to
  pressure and viscosity together.
- B. Build A59 in viscosity now, ahead of pressure. The two solves would then treat a guided solid differently until
  solids catches up.

### Q4. The batched layout (several batches of blocks through a GPU too small for the grid)

Your Ruling 119 deferred pressure's batched GPU passes: on a batched GPU buffer set they return
`kRunOnCallFailed`. Viscosity's batched GPU solve calls them, so it cannot work. Pressure's batched CPU form exists
and is about 50 times slower than one piece.

- **A (recommended). Defer the whole batched layout of viscosity to the same later work as pressure's.**
  `BuildViscosityBuffers` rejects `max_loaded_blocks > 0` with `kBadInput`; one line in design 06 section 12.
  Saves four tasks. The batched form serves GPU memory limits, which a CPU-only form does not address.
- B. Build the batched CPU form, as pressure did, and defer only the GPU form. Three tasks, slow functional tests.

### Q5. One output type for both solves?

When a scene has a viscous ingredient, the step calls the viscosity solve in place of the pressure solve. Pressure
writes its outputs into `pressure::SolvedArrays` (pressure, face velocity, blocking-material velocity, sealed gas
pressure, and a mark that says which step try wrote them). Design 06 writes the same values as separate arguments
with no mark.

- **A (recommended). The viscosity solve writes `pressure::SolvedArrays`** and sets its mark, plus a small extra
  record for what pressure lacks (material face velocity, free solid motion). Transfer and the step read one type.
- B. Keep the design's separate arguments; the step copies them.

Preview of A: `SolveViscosityAndPressure(inputs, settings, cancel, buffers, pressure::SolvedArrays& outputs,
ViscousCouplingArrays extra = {})`.

### Q6. An exact reference in Python for the fit?

The design has no Python reference: its analytic cases check the weights and the solve. The one step they do not
pin exactly is the least-squares fit through four or more nearby face positions (with its independence test at
1e-4). Pressure added an exact fraction reference for its small dense case.

- **A (recommended). One exact reference for the fit only**, `reference/viscosity/fitted_change.py` (standard
  library `fractions`), with cases in `tests/viscosity/data/`, including a nearly dependent set.
- B. None, as the design says.
- C. References for the fit and for the weights.

### Q7. The three exclusions (driven solid cutting cells, inclined solid, size change)

The design lifts each exclusion only when its force test passes. If a test cannot reach its target within the
module, what then?

- **A (recommended). Try each lift as its own task; if the force test misses its target, the exclusion stays, the
  test lands as known-open with the measured numbers, and the module goes on.**
- B. The module is not finished until all three are lifted.
- C. Leave all three exclusions in place for now; lift them in a later module.

### Q8. Error for an input from another grid version

An older plan decision says viscosity reports an input bound to another grid version as `kBadInput`. Pressure
built a separate `kWrongGridVersion`, and viscosity calls pressure's pieces, which return it.

- **A (recommended). Add `kWrongGridVersion` to viscosity, as pressure has it.** Pressure failures map one to one.
- B. Keep `kBadInput`; map pressure's `kWrongGridVersion` to it.

## 5. Task outline for the rewritten plan

Assumes the recommended answers (Q1 A to Q8 A). "GPU" marks a task that touches a `.cu`, `.cuh`, `_gpu.h` or a
`FLUIDITY_CPU_AND_GPU` header. Every task ends with the commit gate (CUDA deferred) and one commit.

0. **Defer the CUDA step at commit speed and cap its build jobs.** Kind integration. Touches
   `tools/check_commit.py`, its test, `AGENTS.md` (gate), `tests/pressure/air_pockets_steps_in_every_thread_order.test.cc`.
   Built separately.
1. **Check every rung for a zero diagonal under a connection scale.** Kind numerics. Touches
   `src/fluidity/pressure/coupled_solve_pieces.*` and its tests (F21).
2. **Write the viscosity section of the method paper: rate points, solids and the liquid surface.** Kind
   mechanical. Touches `docs/method-paper/fluidity-method.typ`, `figures/viscosity_*.typ`, `docs/glossary.md`.
3. **Write the method paper: the two loops, the coupled terms and the exclusions.** Kind mechanical. Touches the
   same files.
4. **Add the viscosity error codes and the module's build lines.** Kind mechanical. Touches
   `src/fluidity/viscosity/{viscosity_error.h,.cc,.test.cc,CMakeLists.txt}`, `CMakeLists.txt`,
   `tests/CMakeLists.txt`, `tests/viscosity/CMakeLists.txt`.
5. **Add the rate point types and the weight formulas.** Kind numerics. GPU (shared header). Touches
   `deformation_rate.h`, `deformation_rate.test.cc`, `deformation_rate.shared.gpu_compile.test.cu`.
   Rejects: arithmetic mean, mean by mass, open volume (F29).
6. **Add the viscosity advice numbers.** Kind numerics. Touches `viscosity_advice.{h,cc,test.cc}`.
7. **Define the face positions a fitted rate point reads.** Kind definition. Touches
   `tests/viscosity/fitted_positions.test.cc`. Reference: every face piece whose centre lies in the window, found by
   a sweep over the whole grid.
8. **Fit the change through four nearby positions.** Kind numerics. GPU (shared header). Touches
   `fitted_change.{h,test.cc}`, `fitted_change.shared.gpu_compile.test.cu`, `reference/viscosity/fitted_change.py`,
   `tests/viscosity/data/fitted_change_cases.txt`.
   Rejects: an independence test on the raw positions instead of the scaled ones; three positions accepted.

   **CUDA check** (group: Tasks 5, 8).

9. **Check what a scene asks of viscosity.** Kind numerics. Touches `viscosity_capability.{h,cc,test.cc}`.
10. **Build the viscosity buffers and their memory estimate.** Kind integration. Touches
    `viscosity_buffers.{h,cc,test.cc}`, `viscosity_memory_estimate.{h,cc,test.cc}`.
11. **Add the viscosity test support library.** Kind mechanical. Touches
    `src/fluidity/viscosity/testing/{viscosity_scenes.h,viscosity_scenes.cc,CMakeLists.txt}`.
12. **Define the edges and faces that get a rate point.** Kind definition. Touches
    `tests/viscosity/rate_point_sets.test.cc`. Reference from cell geometry, not from the build's rule.
13. **Build stretch points on the CPU.** Kind numerics. GPU (shared `_steps.h`). Touches
    `viscosity_points.{h,cc}`, `viscosity_point_steps.h`, `viscosity_points.stretch.test.cc`.
    Rejects: the opposite divergence sign; a dropped `rate_from_solids` (F19, F20).
14. **Build edge shear points and sticking to solids on the CPU.** Kind numerics. GPU. Touches
    `viscosity_point_steps.h`, `viscosity_points.shear.test.cc`. Includes the slip length (A53).
    Rejects: `d` without `lambda`.
15. **Build fitted points, the list by face and the given faces on the CPU.** Kind numerics. GPU. Touches
    `viscosity_point_steps.h`, `viscosity_points.fitted.test.cc`, `tests/viscosity/rate_points.test.cc`.
16. **Apply the two passes and find the power lost on the CPU.** Kind numerics. GPU. Touches
    `viscosity_passes.{h,cc}`, `viscosity_pass_steps.h`, tests.
17. **Build the points and run the passes on the GPU.** Kind device. Touches `viscosity_points_gpu.{h,cu}`,
    `viscosity_passes_gpu.{h,cu}`, `viscosity_stack_gpu.h`, the `kDriverStack` entry, `.gpu.test.cc`.

    **CUDA check** (device; also covers Tasks 13 to 16).

18. **Solve the velocity on the CPU.** Kind numerics. Touches `velocity_solve.{h,cc,test.cc}`.
    Rejects: an unscaled diagonal (two size levels case).
19. **Solve viscosity and pressure together on the CPU.** Kind numerics. Touches
    `solve_viscosity_and_pressure.{h,cc,test.cc}`, `failure_mapping` (F13).
20. **Couple blocking materials and sealed gas in the joint solve.** Kind numerics. Touches the same files.
21. **Test blocking materials and sealed gas beside a viscous liquid.** Kind numerics. Touches
    `tests/viscosity/coupled_scenes.test.cc`, `viscosity_scenes.*`.
22. **Add material faces and free solids as unknowns of the joint solve.** Kind numerics. Touches
    `viscous_solid_types.h`, `solve_viscosity_and_pressure.cc`, tests (Q2 A, Q3 A).
23. **Find the viscous push on every solid.** Kind numerics. Touches `viscous_push.{h,cc,test.cc}`.
    Rejects: a sum in place order; force at the centre (F29).
24. **Test sticking layers, rigid bodies in syrup and the force on solids.** Kind numerics. Touches
    `tests/viscosity/solid_scenes.test.cc`, `viscosity_scenes.*`.
25. **Return every error and stop on cancel.** Kind integration. Touches `tests/viscosity/errors.test.cc` and the
    source files it needs; stale inputs (F12), every pressure failure (F13), internal faults (rule 8a).

    **CUDA check** (group: Tasks 19 to 24 changed shared step headers).

26. **Solve viscosity and pressure together on the GPU.** Kind device. Touches `solve_viscosity_and_pressure_gpu.{h,cu}`,
    `.gpu.test.cc`.

    **CUDA check** (device).

27. **Couple the extra terms on the GPU.** Kind device. Touches the same GPU files and tests.

    **CUDA check** (device).

28. **Test two viscosities, energy, the free surface, rest and points built per range.** Kind numerics. Touches
    `tests/viscosity/viscosity_scenes.test.cc`.
29. **Test syrup on a snow layer.** Kind numerics. Touches `tests/viscosity/snow_layer.test.cc`.
30. **Lift the exclusion for an inclined solid.** Kind numerics. Touches the capability check, the point steps,
    a test; known-open if the target is missed (Q7).
31. **Lift the exclusion for a driven solid cutting cells.** Kind numerics. Same files.
32. **Lift the exclusion at a size change.** Kind numerics. Same files.

    **CUDA check** (group: Tasks 30 to 32 changed shared step headers).

33. **Run the viscosity scenes on the GPU and repeat a run.** Kind device. Touches
    `tests/viscosity/*.gpu.test.cc`.

    **CUDA check** (device).

34. **Compare with the values the proof of concept's tests expect.** Comparison only. Touches
    `tests/viscosity/proof_of_concept_values.test.cc`.
35. **Comment pass, as-built record, full gate and push.** Kind integration, Opus final review split by area.
    Touches comments only, design 06 section 12, `docs/gpu-runs.md`, `docs/known-open-physics.md`. Ends with
    `env -u VIRTUAL_ENV uv run python tools/check_commit.py --speed full && git push origin rebuild; echo "exit $?"`.

With Q2 B, Tasks 22 to 24 shrink to the fixed and driven solids and the slip-length part of Task 14 moves out. With
Q4 B, add three batched CPU tasks after Task 25 (buffers, points per batch, the solve in batches). With Q7 C, drop
Tasks 30 to 32.

Not checked here: the solids, materials and step designs (08, 07, 10) for how they will consume viscosity's
records; whether every pressure piece viscosity calls accepts arrays built by viscosity's buffers on the same
processor; the release time of each section 7 scene.
