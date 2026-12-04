# Pre-flight of the pressure plan (written 2026-12-04)

Plan checked: `docs/superpowers/plans/2026-11-14-rebuild-05-pressure.md` (3,319 lines, 63 tasks + 47a), here `P:<line>`.
Design: `docs/superpowers/specs/modules/05-pressure-design.md`, here `D:<line>`. Built code: `FluidiTy-rebuild` at
`f2cda2be` (branch `rebuild`), paths below relative to it. Transfer ledger:
`.superpowers/sdd/2026-11-30-rebuild-04-transfer/progress.md`. Nothing was built or run.

## (a) Verdict: rewrite the plan whole

Patching would not leave a plan that "always reads as current" (plan rule 10,
`specs/modules/00-how-to-write-a-module-plan.md`):

1. Every file path is wrong (84 `native/` references; tests named `*_test.cc` beside the code, no `tests/pressure/`,
   no functional tier). Every task's **Files** block changes.
2. The plan carries ~60 dated "Amended ..." paragraphs and struck-through text; rule 10 forbids revision sections
   inside a plan. Transfer was rewritten whole for the same reason (`2026-11-14-rebuild-04-transfer-revisions.md`).
3. It is 3,319 lines against the rule's 500 to 900, and many tasks exceed one 20-50 minute run (area 6).
4. It lacks the task fields every plan now has: `Brief:`, `Review:`, `Needs:`, `Touches:` (rule 5a, 6), and the
   `definition` tasks rule 4a requires for set-defining rules (the border/corner sets, the batch cut, the label join).
5. Rulings 5, 7, 17 and 18 and the failure-key and stack patterns change the contents of many tasks, not only words.

What can be kept: the numerics (design steps, constants, hand-computed fixtures of Tasks 4 to 10, 23, 24, 34, 44 to
50), the Review Focus list, and the order of the operations. The pressure design needs a short as-built pass first
(area 5 and items 2.1, 2.2, 3.1 below), as designs 02 to 04 had.

## (b) Findings

### Area 1: working rules (10 findings)

1.1 **C++ standard.** P:22, P:46 say host C++23, device and shared headers C++20. This is what is built:
`CMakeLists.txt:4` (`CMAKE_CXX_STANDARD 23`), `:24` (`CMAKE_CUDA_STANDARD 20`), `AGENTS.md` "Language" ("Host code is
C++23 and uses `std::expected`"). The C++20 + clang-format 19.1 + Abseil rules of the planning checkout's `AGENTS.md`
belong to `main`, not to `rebuild`. *Change:* none for the standard; the rewrite cites `rebuild`'s `AGENTS.md` as the
authority, as the transfer plan does.

1.2 **Tool versions.** P:23, P:51, P:94 say clang-format and clang-tidy 23.1 "the versions `pyproject.toml` pins".
Built: `pyproject.toml` pins `clang-format==23.1.5`, `clang-tidy==23.1.4`. *Change:* none in substance; say "the
pinned versions" without the number, so the plan does not go stale again.

1.3 **Layout.** P:15 ("Folder `native/fluidity/pressure/`"), 84 `native/` paths, P:230 grep proof
(`native/fluidity/grid/*.h`, `native/fluidity/base/run_memory.h`). Built: `src/fluidity/<module>/`, functional tests
in `tests/<module>/` (`AGENTS.md` "Structure", "Names of test files"). *Change:* `src/fluidity/pressure/`,
`tests/pressure/`, `reference/pressure/`.

1.4 **Test file names and tiers.** P:74 "`TEST(...)` in `*_test.cc` beside the code"; every task names
`<name>_test.cc`, `<name>_steps_test.cc` (19 times), `<name>_gpu_test.cc`, `<name>_no_gpu_test.cc`,
`pressure_scene_test.cc`. Built rule: `<header>.test.cc`, `<header>.<topic>.test.cc`, `<header>.gpu.test.cc`,
`<header>.no_gpu.test.cc`, `<header>.shared.gpu_compile.test.cu`; a test that loops over generated input, replays every
thread, runs many steps or a scene is **functional** in `tests/<module>/<what it exercises>.test.cc` with `TIER
functional` (`AGENTS.md` "Unit tests and functional tests"; `cmake/fluidity_targets.cmake:161-223`). Examples as
built: `tests/transfer/particles_to_grid_steps_in_every_thread_order.test.cc`, `tests/transfer/*_on_gpu.test.cc`.
*Change:* every steps test, every "100 random grids"/"500 random fields" test, every scene test (Tasks 36-39, 49, 50,
61) and every batched test becomes functional with sizes as numbers; unit tests stay ≤ 50 ms in debug.

1.5 **Test support names.** P:81, P:213-214, P:842-844, P:1502: `fluidity_base_test_support`, `base/test_support.h`,
`fluidity_grid_test_support`. Built: `fluidity_base_testing` (`src/fluidity/base/CMakeLists.txt:39`,
`base/testing/base_support.h`), `fluidity_grid_testing` (`src/fluidity/grid/CMakeLists.txt:46-47`),
`fluidity_particles_test_support`, `fluidity_transfer_test_support` (`src/fluidity/transfer/CMakeLists.txt:115`).
`CheckWithinTolerance`, `CheckSameBitsOrBothNaN`, `WriteResultDigest`, `ToBits`, `BuildBufferHolding`, `ReadAll` exist
there. *Change:* use the built names; the module's library is `fluidity_pressure_test_support` (owner question 4).

1.6 **Pressure test helpers break the file-name rule.** P:839-841 `pressure_test_scenes.{h,cc}`,
`pressure_test_scenes_test.cc`; P:2701 `number_arrays_for_tests.h`. `AGENTS.md` "Names of test files": nothing outside
`testing/` and `tests/` carries the word `test`. *Change:* `src/fluidity/pressure/testing/pressure_scenes.{h,cc}`,
`testing/pressure_scenes.test.cc`, `testing/number_arrays.h`.

1.7 **Gate steps.** P:183-184 and P:219 ("seven `PASS` lines: format, rules, cpu debug, cpu release, tidy, paper,
cuda"). Built (`AGENTS.md` "Commands"; transfer plan "Gate"): nine steps, format, rules, message, cpu debug, cpu release,
tidy, paper, proof, cuda; speeds `quick` (exit 3, never the gate), `commit`, `full` (before a push); `--allow-dirty`
only for work in progress; the proof step only in a worktree with the Lean project. *Change:* copy the transfer plan's
"Gate" bullet.

1.8 **GPU commit line.** 16 tasks end with body `CUDA: compiled, not run` (P:704, 969, 1086, 1125, 1199, 1318, 1357,
1390, 1498, 1627, 1723, 1839, 1933, 2547, 2602, 3179). Built rule: the last line is `GPU: compiled, not run`
(`AGENTS.md` "PASS message"; resume card "Rules that are easy to get wrong"). *Change:* that line.

1.9 **Pushing and history.** P:36 "Never `git push`"; P:38 "History on `rebuild` may be rewritten. A defect found
later is fixed in the commit that introduced it"; P:1756, 2651, 2692, 3216 "fix the owning commit (rebase)"; P:3249
`git commit --fixup` / `git rebase --autosquash`. Now: `rebuild` is pushed after a passing `full` gate, a push only
adds commits (`--force-with-lease` is refused, resume card "Lessons"), implementers never rebase (dispatch template),
transfer fixed defects in new commits (fix batches). `fixup` is also a banned process word in messages (`AGENTS.md`
"PASS message"). *Change:* fixes are new commits before the push; folding only for unpushed commits, by the
coordinator; Task 62 step 2 rewritten. No pull request; no AI trailer; session note by `tools/add_session_note.py`
(P:39-42 already right; notes never pushed).

1.10 **Known-open tests.** P:166-174 and Tasks 36, 38: `DISABLED_` prefix plus an `add_test(... LABELS known_open)`.
The gate fails any ctest entry whose labels hold neither `unit` nor `functional` (`tools/check_commit.py:473-481`), so
that entry as written fails `cpu`. `docs/known-open-physics.md` does not exist on `rebuild`. No module has used the
pattern. *Change:* owner question 5.

### Area 2: names used from grid, particles, transfer, contact, base (14 findings)

2.1 **`same_level_blocks`** (P:902, D:1105). Built: `GridTables::same_size_level_blocks` (`grid/grid_tables.h:130`);
`bigger_block`, `smaller_blocks` match.

2.2 **Base working-buffer signatures in design 4** (D:1027-1038): `ComputeTreeSum(values, count)`,
`ComputeTreeDot(first, second, count)`, `BuildStableOrder(keys, count, previous_order, order)`. Built: each takes its
buffers last: `base/ordered_sums.h:102`, `:119-120`, `:133-134` (`SumBuffers&`); `base/stable_order.h:94-100`,
`:117-122`, `:143-150` (`OrderBuffers&`). The plan's amended text is right; the design is stale.
`MemoryWhere { kRunOn, kCpu }` (D:1043) has a third value `kDriverStack` (`base/memory_count.h`, enum `MemoryWhere`).

2.3 **Test grids.** P:850-853, P:2843, P:2850: `grid::StaggeredGrid BuildBoxGrid(...)`, `BuildTwoLevelGrid(...)`,
`BuildTallBoxGrid(...)` returned by value. A `StaggeredGrid` cannot exist without its `GridBuffers`, builder buffers
and `RunMemory` (`grid/staggered_grid.h:298`, `:402`); built tests use
`std::expected<grid::TestGrid, grid::GridFailure> BuildTestGrid(const GridInputs&, const GridSettings&)`
(`grid/testing/grid_support.h:376-405`), and transfer's builders return `TestGrid` (`transfer/testing/transfer_scenes.h:96,
103, 107`). *Change:* the pressure builders return `std::expected<grid::TestGrid, grid::GridFailure>` and take
`RunOn`; reuse decision in owner question 4.

2.4 **Random grids.** P:1543, P:2878 "100 random grids (grid_test_support)". Built: `BuildShuffledRandomGrids`,
`kRandomGridCount`, `kRandomGridSizeLevelCount` (= 4), `FindRandomGridsWithCheckers` in `grid/testing/grid_support.h:32-38,
408`; "three-level grids" must be chosen from these. These tests are functional (1.4).

2.5 **Every-thread replay.** P:79-80 and every device task describe a hand-written loop. Built helper:
`grid/testing/thread_replay.h` (`LaunchOrder`, `kLaunchOrders`, `ApplyEveryThreadOfLaunch`,
`ApplyEveryThreadOfSizedLaunch`), used by transfer. *Change:* name it in every device task.

2.6 **`math::Length`** (P:963) is in `base/vec3.h:99`, not `base/scalar_math.h`. Same bits: yes (`scalar_math.h:9-12`).

2.7 **Missing math functions for the open sea.** Task 10 needs `tanh` (dispersion, P:636) and the Stokes wave needs
`sinh`/`cosh`; Task 11 runs the wave per face on the GPU. `base/scalar_math.h:23-25` owns Floor, Abs, Sqrt, Cbrt, Exp,
Expm1, Log, Pow, Sin, Cos, Min, Max, IsFinite, IsNan only. *Change:* a first base task adds `math::Tanh`, `Sinh`,
`Cosh` (may-differ group) with tests, or the open-sea math is written with `Exp` (state which; it changes CPU/GPU
tolerances). `math::Expm` (P listed it only as `math::Expm1`, which exists at `scalar_math.h:128`).

2.8 **Grid version names.** P:146 "`grid_version()` or `block_count()`" of an input. Built: `GridValues::grid_version()`,
`block_count()` (`grid/grid_values.h:92-98`) match; the grid side is `StaggeredGrid::version()` and
`counts().cell_blocks`; `grid::CheckGridVersion(grid, version)` exists (`grid/grid_values.h:401`). *Change:* name
`CheckGridVersion` and map its failure in the module's one mapping function.

2.9 **Grid value builders.** Only `RunMemory&` forms exist: `BuildCellValues(RunOn, max_cell_blocks, RunMemory&)` and
`BuildCellValues(const StaggeredGrid&, RunMemory&)` (`grid/grid_values.h:249-327`). The plan uses them that way.
Matches.

2.10 **Particles read.** `BuildFieldsToRead(const ParticlesTry&, std::size_t material_index, grid::CellBlockRange)`
(`particles/particles_try.h:125`) matches P:898 and D:1104. Transfer also needs `ParticlesTry::material_count()`
(Ruling 3) and checks grouping with `CheckGrouping(..., GroupingSettings{})` before reading (transfer plan "Inputs").
*Change:* `ComputeDistanceToSurface` states the same check order and maps `ParticlesFailure` as transfer's
`failure_mapping.h` does (kGroupingStale and kMovedTooFarSinceGrouped to a pressure error; owner question 1 covers
`kInternalFault`).

2.11 **Contact.** `contact::DomainBox`, `contact::DomainSide` exist (`contact/solid_shapes.h`). Matches.

2.12 **Transfer.** `CellsFromParticles` (`mass`, `rest_volume`, `current_volume`, `ingredient_volume`),
`ComputeMixtureDensity`, `ComputeSensedVolumeRatio` (`transfer/cells_from_particles_steps.h:63`, `:72`),
`GridFromParticles::mass` in kg (`transfer/grid_from_particles.h:35`) all match D and P:2029.

2.13 **Memory estimate entry of working buffers.** P:741-744 (A58): "given count 1, `bytes_each = bytes_per_item * n
+ fixed_bytes`". `bytes_each` is `std::uint32_t` (`base/memory_count.h`, `MemoryEstimateEntry`); base documents the
entry as `counted_per kGivenCount, bytes_each 1, given_count = bytes` (`base/stable_order.h:163-165`), and grid does so
(`grid/grid_memory_estimate.cc:121-144`, `BuildGivenEntry(name, bytes, 1, copies)`). *Change:* swap the two.

2.14 **Buffers type.** D section 3 and P:747 return `std::unique_ptr<PressureBuffers>`; transfer returns
`TransferBuffers` by value, move-only (`transfer/transfer_buffers.h:127-128`), and builds each output array with its own
builder (`transfer/transfer_arrays.h:65-94`). Not wrong; noted for the rewrite to keep or align consciously.

### Area 3: rulings 5, 7, 13-24 and earlier patterns (11 findings)

3.1 **Ruling 17 (no `std::array`, no runtime-indexed namespace-scope array in a shared header read on the device).**
P:436 `inline constexpr int kCellTetrahedra[6][4]` in shared `geometry_clip_math.h`, indexed at run time per
tetrahedron. *Change:* a `FLUIDITY_CPU_AND_GPU` function returning the corner of (tetrahedron, vertex), or the table
local to the function, as transfer's `ComputeFillRadiusInCells` replaced `kFillRadiiInCells`. Same check for the 18
curvature-sample offsets (P:483-485) and any per-axis table. Fixed-size members are C arrays with the
`NOLINTNEXTLINE(modernize-avoid-c-arrays)` comment (`transfer/transfer_status_record.h:40-41`).

3.2 **Failure key and the second launch.** P:1078-1080 packs `(step, cell_index, face_piece_index)` in 64 bits and
takes a minimum; P:2052 etc. are silent on how the full `PressureFailure` reaches the CPU. Built pattern:
`kNoFailureKey = ~0` (`transfer/transfer_status_record.h:29`, `grid/grid_build_status.h`), `atomicMin` on a status
record, then a second launch (`WriteFailureOf...`) by the thread whose key equals the minimum writes the failure record
(`transfer/grid_snapshot_gpu.cu:55-94`, `particles_to_grid_gpu.cu:95-151`, `grid_to_particles_gpu.cu:75-116`), split by
pass so each write kernel stays small (ledger, Task 24 review). *Change:* every pressure device task uses it; a shared
`pressure_status_record.h` with `static_assert` layout and a `.shared.gpu_compile.test.cu`.

3.3 **Stack frames and the driver stack.** Absent from the plan. Built: each `.cu` compiled with `-Xptxas=-v`
(`transfer/CMakeLists.txt` `set_source_files_properties`), frames written in the `_gpu.h` header with a constant
(`transfer/particles_to_grid_gpu.h:17-31, 99-116`), a `Read...StackOnGpu` pinned by a gpu test, a reserve at buffer build
(`ReserveParticlesToGridStackOnGpu`, `transfer/transfer_buffers.h:106-107`), and a `MemoryWhere::kDriverStack` entry
(`transfer/transfer_memory_estimate.h:86`, `BuildTransferStackEstimate`). The ladder's per-blob Cholesky of up to 32
cells (P:1520-1524) and the 18-sample curvature will have large frames. *Change:* each device task measures and
writes; Task 12 adds `BuildPressureStackEstimate`; `BuildPressureBuffers` reserves the largest frame.

3.4 **Publish outputs only on success.** P:143-145 and Task 59 (P:3105-3107) have it for `SolvePressure`; transfer's
contract is wider: a failed stage writes no output value and marks its output not valid (`step_try` 0, transfer plan
"Failure contract"). The pressure outputs (`GeometrySnapshot`, `SolvedArrays`, `AirPocketArrays`) have no validity
mark. *Change:* state per function which output is invalidated on failure, or owner question 2.

3.5 **Ruling 5 / plan rule 8a: `kInternalFault`.** P:325-357 builds 17 values ending `kRunOnCallFailed,
kOutOfMemory`; no `kInternalFault`. Grid, particles and transfer all have it before `kOutOfMemory`
(`grid/grid_error.h`, `particles/particles_error.h`, `transfer/transfer_error.h`). Plan rule 8a requires it with a
private-form test per impossible state, and `BufferError::kSizeMismatch` maps to it. *Change:* owner question 1.

3.6 **One failure mapping.** Transfer maps every grid, particles and base failure in `failure_mapping.h`
(`ToTransferFailure`), one file, with a test (`transfer/failure_mapping.test.cc`). P:142-147 says "through one mapping
function" without a file. *Change:* `pressure/failure_mapping.h` in Task 3.

3.7 **Ruling 7 ("identical" = every field equal, padding excluded).** P uses "bytes equal"/"identical bytes" in ~40
tests, including structs with padding (`CellGeometry`, `FacePieceGeometry`, `MaterialBoundary` index then double,
`PressureFailure`, `CellEquation`). Built: `ToFieldWords` and `_SameFields` test names (transfer plan "Fields, not
bytes"; `transfer/testing/transfer_scenes.h:24`). *Change:* field words for structs, bits for doubles; rename tests
`_SameFields`; digests from field words.

3.8 **Shared steps headers.** P names `<name>_math.h` for per-element formulas and `<name>_steps.h` only for some device
tasks. Built transfer: `<operation>_steps.h` per operation, plus named shared formula headers, each with a
`.shared.gpu_compile.test.cu` (`LABEL no_gpu`) in `src/fluidity/transfer/CMakeLists.txt`. *Change:* keep the
`_math.h` formula headers, add `<op>_steps.h` per GPU operation, and a gpu-compile test per shared header.

3.9 **TreeSum / partial order.** P:148-153 (one partial per cell block, then `math::TreeSum` in block order; per-group
partials) agrees with `base/tree_sum.h` and `base/ordered_sums.h`. But `block_sums.h` arrives in Task 28 while Tasks 24
and 26 already need per-group totals (P:1270-1276, P:1328-1329 "writes the per-group partials directly"). *Change:*
create `block_sums.h` / `block_sum_steps.h` before Task 24 (see 6.3).

3.10 **Ruling 18 (exact rational reference, no NumPy) and Ruling 13 (gate runs `reference/`).** P:22 and P:212-214
expect `reference/` as a uv project with NumPy; Task 51 (P:2723) writes a SciPy sparse solve and JSON cases under
`reference/pressure/cases/`. Built: `reference/transfer/least_squares.py` uses `fractions.Fraction`, stdlib only, no
`pyproject` in `reference/`; its cases file lives in `tests/transfer/data/` and is read through a compile definition
(`tests/transfer/CMakeLists.txt`, `FLUIDITY_LEAST_SQUARES_CASES_PATH`); the Python test checks the file is current.
`pyproject.toml` has no NumPy or SciPy. *Change:* owner question 3.

3.11 **Vocabulary (glossary bans fail the `rules` step).** `tools/check_rules.py:162` makes a glossary "Never say" word
a FAIL in every scanned file (src, tests, paper). Banned words in names or comments the plan would add: `slab`
(Plate; P:2625-2648, 3206 tests `WaterOnSnowSlab_*`, `LightSnowSlab_*`, `LightSlab_*`), `pool` (RunMemory; P:1278
`TwoPoolsAndAChamber`, P:2233 `TwoPoolsUnderOneBlob_*`, P:1280, 1556, 1773), `piston` (wave_paddle; P:1749
`PistonReceivingVolume_KnownOpen`), `tank` (DomainBox; P:1746, 2526, 3019), `gap` (solid; P:1111 "a gap of air"),
`refuse` (reject; P:155, 2136, 2205). One-sense NOTE: `row (alone)` in test names `BuffersRowsMatchBuffersSizes`,
`OnCpu_BuffersBytesMatchRows`, `OnGpuRows_...`, `CouplingRows`, `BatchedLayout_RowsSplitByWhere`,
`..._AllocatesWhatTheRowsSay` (grid says "entries"). The dispatch template also keeps out `sample`, which design 3
uses in `CurvatureSamples` (glossary bans `sample` only in two senses, `docs/glossary.md:40, 246`). *Change:* rename;
`CurvatureSamples` in owner question 6.

### Area 4: test scenes and helpers (5 findings)

4.1 **Scene builders duplicate transfer's.** P:850-866 builds `BuildBoxGrid`, `BuildTwoLevelGrid`, its own solid
coverage from functions. Built: `BuildUniformGrid`, `BuildSizeStepGrid` (two size levels), `BuildOneLayerGrid`,
`ApplySolidsAtFacesByFunction`, `BuildSceneParticles`, `BuildGridFromParticlesByFunction`
(`transfer/testing/transfer_scenes.h:20-27, 96-107, 157, 302`); Ruling 6 made transfer's helpers its own and
`particles` support "reused, not extended". *Change:* owner question 4.

4.2 **Particles in Task 14.** "particles of material 0 at the cell-eighth centres of every cell" (P:916-918) need real
`ParticlesTry` contents: built only through `AddParticles` and `GroupParticlesByBlock`; ids cannot be chosen (transfer
plan "Test scenes"). Transfer's `BuildSceneParticles` does this. *Change:* name the helper.

4.3 **`PressureBuffersHeld` with `std::optional<RunMemory>`** (P:868-876). Grid's `TestGrid` holds one
`RunMemory`; transfer's `GridFromParticlesWithMemory` pairs memory with outputs (`transfer_scenes.h:302`). Workable;
the member order rule is right. Needs to live in `testing/`.

4.4 **Data files.** Task 51 and 53 store JSON under `reference/pressure/cases/` and
`native/fluidity/pressure/testdata/` (P:2697-2701, P:2765). Built: `tests/<module>/data/` (`tests/transfer/data/`).

4.5 **Task 53 builds `main`** (P:2768-2771: `git archive`, build `main`'s CPU preset). Transfer review C1 forbade
building `main`; transfer Task 28 compared with the values `main`'s own tests expect, read with `git show`
(revisions file, 2026-11-30 fix 1; resume card "Never build or check out `main`"). *Change:* rewrite Task 53 that way.

### Area 5: pressure design against the built transfer (7 findings)

The hand-off itself matches: `ComputeWasSolved(equations, grid::FaceValues<std::uint8_t>& was_solved,
grid::CellValues<std::uint8_t>& cell_was_solved)` (D:760-761) gives the two arrays transfer reads in
`SaveGridAfterPressure(..., const grid::FaceValues<std::uint8_t>* was_solved, ...)` (`transfer/grid_snapshot.h:214`)
and `GridToParticlesInputs::cell_was_solved` (`transfer/grid_to_particles.h:74`). `SolvedArrays::velocity_after_pressure`
covering every piece, unsolved ones at `velocity_before_pressure` (D:654, 672), is what the fill needs
(`grid_snapshot.h:178-181`).

5.1 **Blocking-material sets are "written by no solve" in transfer.** D:1145-1147, D:1164: after the A18 solve
`solids::ApplyPressureToMaterials` writes each blocking set's `GridFromParticles::velocity`. Transfer design 04:228-232,
868-870 and `grid_to_particles.h:71-74` say snow and springy-solid sets pass `was_solved`/`cell_was_solved` null ("null
when none did"). *Change:* design 05 states that blocking sets pass both null (their faces carry mass and are
`kFromParticles` sources), or the owner amends transfer's wording (owner question 7).

5.2 **A blocking face with mass but no velocity.** D:509-513, P:2029 accept `face_mass > 0`. Built: a face at or
below `min_weight_sum_at_face` is `kTooFewParticles`, velocity 0, mass still > 0 (`transfer/particles_to_grid.h:87`,
`grid_from_particles.h:39`). *Change:* entry criterion `value_kind == kFromParticles` in D and in solids'
`BuildBlockingMaterialFaces` (solids design not checked).

5.3 **What "solved" buys downstream.** D:758-761: `was_solved` = 1 on every piece with a `CellConnection`. Built: only
a solved `kNoValue` face becomes `kFromSolve`; a solved `kTooFewParticles` face stays a non-source; a solved source is
used only on its own plate side with `outside_solid` set (`transfer/grid_snapshot_steps.h:145-148`,
`transfer/fill_face.h:62-77`). *Change:* state it in D's transfer paragraph (D:1108); pressure code unchanged.

5.4 **Aliasing the step must respect.** `SaveGridAfterPressure` fails `kBadInput` when `velocity_after_pressure` is the
snapshot's velocity, `was_solved` is its `is_source` or `outside_solid`, or `was_solved` is given to a snapshot built
without `filled_from_solved` (`grid_snapshot.h:186-195`). D:652-656, 1174-1176 do not say the step owns separate
`was_solved`/`cell_was_solved` arrays and builds the liquid's after-pressure snapshot with `FilledFromSolved::kKept`
(`transfer/transfer_arrays.h:74-83`). *Change:* add to D:1174.

5.5 **`ComputeFilledVelocity` advertised for pressure.** `transfer/filled_velocity.h:17` ("Used by: ... the pressure
solve") and design 04:241, 618 say pressure may call it on the before-forces snapshot; D and P never use it. *Change:*
owner question 8.

5.6 **Where `velocity_before_pressure` comes from.** D:1110 "after the force stages". Order as built in design 04:950:
forces, `CollideSolids` on every set, open-sea relaxation (D:99), then the solves. *Change:* say so at D:1110, as D:512
does for blocking faces.

5.7 **All-zero mask.** D:294-296 lets `ComputeDistanceToSurface` take an all-zero `material_is_counted`; transfer's
`ToMaterialSetKey` rejects it (`transfer/material_set.h:45-49`, `kBadInput`). No conflict as long as pressure never
passes that mask to transfer; state it in the function's `Requires`.

Not verified (area 5): that `ComputeWasSolved`'s arrays are on the processor of the transfer stage's grid in the
batched layout (`grid_snapshot.h:182-187` requires it; D:691-692 allows CPU-memory arrays); that `CellsFromParticles`
written for `blocks` only gives pressure the mixture density of border cells of a batch
(`cells_from_particles.h:71`, "no border is loaded"). The solids, gas and viscosity designs were not read.

### Area 6: size and order (8 findings)

6.1 **Tasks too large for one 20-50 minute run** (rule 6, rule 10 "no task over about 60 lines"): Task 12 (P:706-822,
~25 estimate entries, 117 lines), Task 23 (four plan additions, eight tests), Task 44 (P:2002-2126, two structs, five
`EquationInputs`/`SolvedArrays`/`BufferSizes` additions, three formulas, estimate entries), Task 47 (P:2247-2446, the
A24 blob forms, `ComputeBlockingMaterialVelocities`, the A26/A27 `CoupledVelocities` forms, ~20 tests, ~200 lines),
Task 47a (CPU and GPU, seven files, ~100 lines), Task 48 (GPU of 45-47), Task 55 (twelve functions), Task 57 (five
functions batched), Task 59 (the whole batched solve and every piece), Task 60 (seven `.cu` files). *Change:* split
each by function or by form (A24 forms; A26/A27 forms; GPU per operation).

6.2 **Task 47a runs out of order.** It needs `solids/guide_math.h` from the solids module (08), after pressure
(P:216-219, P:2472). *Change:* move it to a later group run with solids (like the A64 group), and leave Task 23 with
the unguided `free_solid_inverse_inertia`; or build the unguided term only and let solids' plan own the change. Owner
question 9.

6.3 **`block_sums.h` comes after its first users** (Tasks 24, 26 need per-group totals; Task 28 creates it). Move it
into Task 12 or a small task before Task 23.

6.4 **`pressure_equations.h` created by Task 20** (P:1100-1102) only to hold `MaterialBoundary` and `kNoEquation`, and
`pressure_solve.h` created by Task 29 with two types: fine, but the rewrite should give each header one creating task
listed in `Touches`.

6.5 **Set-defining rules without a `definition` task** (rule 4a): the corner places written for a range and its border
(design 4 "From the grid as built", D:1068-1090: the position rule for corner values), the batch cut and stacked
borders (Task 55), the label join across batches (Task 56), the "touching air" set of `around_surface_cells` (P:906-907).
Each needs a defining test against a brute-force reference before its implementing task.

6.6 **Device tests in the same task as device code** (rule 3) holds for most tasks, but Task 39 adds GPU scene tests
for Tasks 36-38 and Task 41 runs after Task 40: fine as written; keep it.

6.7 **Scene tests at sizes that may not fit** (functional ≤ 60 s release, 1,800 s debug): Task 39's 128^3 box (gpu
only, fine); Task 40's two 100-step loops, Task 49's 500-step loops, Task 50's 3,142-step loop on the CPU. Sizes must be
checked against the time rule before dispatch, never cut by the implementer.

6.8 **Method paper layout.** P:262-264 creates `docs/method-paper/sections/pressure.typ`; built: one file
`docs/method-paper/fluidity-method.typ`, figures prefixed by module (`figures/grid_*.typ`, `particle_*.typ`,
`contact_*.typ`). The plan's own fallback applies: inline section, `figures/pressure_*.typ`.

## (c) Owner decisions

1. **`kInternalFault` in `PressureError`.** (a) Add it before `kOutOfMemory`, map `BufferError::kSizeMismatch` and
   impossible grid/particles states to it, one private-form test each, as grid, particles and transfer did.
   (b) Map those states to `kBadInput`. (c) Leave them as assertions. *Recommended: (a)* (plan rule 8a, Ruling 5).

2. **Validity of outputs after a failure.** (a) Each output struct gets a validity mark (a try number or grid version
   set to 0 on failure), as transfer's `step_try`. (b) Outputs simply "unspecified" after failure, the step drops the
   try. *Recommended: (a)* for `GeometrySnapshot` and `SolvedArrays`; it is cheap and testable.

3. **The dense Python reference (Task 51).** (a) Exact `fractions.Fraction` elimination on small hand cases (tens of
   cells), stdlib only, cases in `tests/pressure/data/` (Ruling 18's form). (b) Add NumPy/SciPy to the tool
   environment and keep the plan's sparse solve. (c) Drop the Python reference; keep the hand fixtures and the Lean
   proof. *Recommended: (a)*: no new dependency, the cases are small, and an exact answer is a true reference.

4. **Pressure test scenes.** (a) Pressure's own `testing/pressure_scenes.*` built on grid's `BuildTestGrid` and
   particles' support, library `fluidity_pressure_test_support`. (b) Link and reuse transfer's
   `fluidity_transfer_test_support` (`BuildSizeStepGrid`, `BuildSceneParticles`, ...). (c) Move the shared builders
   into grid/particles `testing/`. *Recommended: (a)*, reusing grid and particles support only, as Ruling 6 did for
   transfer.

5. **Known-open tests.** (a) Keep the `DISABLED_` + `WILL_FAIL` entry but give it the `functional` (or `unit`) label too,
   and create `docs/known-open-physics.md`. (b) Leave known-open physics out of ctest: a disabled test plus the
   document line only. (c) Change the gate to accept a `known_open` label. *Recommended: (a)*: no tooling change, the
   failure stays visible.

6. **`CurvatureSamples` and "samples".** (a) Keep it: the glossary bans `sample` only in two other senses.
   (b) Rename (for example `CurvaturePoints`). *Recommended: (a)*, adding a glossary row for the curvature sense.

7. **Who marks blocking-material faces solved.** (a) Blocking sets pass `was_solved` null; their faces are particle
   sources; design 05 says so. (b) Pressure also produces a `was_solved` per blocking set and transfer's wording
   changes. *Recommended: (a)*: no code change in transfer.

8. **`ComputeFilledVelocity` for pressure.** (a) Drop "and the pressure solve" from `transfer/filled_velocity.h:17` and
   design 04. (b) Decide where pressure uses it (for example liquid-to-air pieces with no particle velocity).
   *Recommended: (a)*: the pressure design never needed it.

9. **Guided free solids (Task 47a).** (a) Move it to a later group that runs with the solids module; pressure ships
   the unguided term. (b) Build solids' `guide_math.h` now, as a pressure-first task. (c) Keep the plan's "run after
   the solids task" note. *Recommended: (a)*: the module closes in order, as A64's group does.

10. **Plan form.** (a) Rewrite the plan whole from the design after its as-built pass (transfer's route), with the
    revisions file. (b) Patch in place. *Recommended: (a)*, for the reasons of the verdict.
