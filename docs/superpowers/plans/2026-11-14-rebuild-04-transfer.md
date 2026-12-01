# Rebuild Transfer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task
> by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `src/fluidity/transfer/`: velocity moved from particles to the grid's faces and back, once per material
set, with the same-side weight rule, the two grid snapshots and their filled faces, the fitted and the exact velocity
change kept distinct, the mixing formula and the per-cell sums of a set, on the CPU and (compiled, not run) on the GPU.

**Architecture:** Namespace `fluidity::transfer`. Five operations (`ParticlesToGrid`, `SaveGridBeforeForces`,
`SaveGridAfterPressure`, `GridToParticles`, `ComputeCellsFromParticles`), each with one public header, a private
`_cpu.cc` and, where it runs on the GPU, a `_gpu.cu` declared in a private `_gpu.h`; all call the same shared formula
headers. Every face sum has one writer that visits its particles in the fixed order of design 5.2 (face-owned sums,
design 6). Inputs of modules that do not exist yet (`SolidsAtFaces`, the solves' velocity after pressure, `was_solved`,
`cell_was_solved`, internal force) are built by hand in this module's tests.

**Tech Stack:** as `AGENTS.md` "Language" on the branch (host C++23, device C++20 subset); Typst and CeTZ for the method
paper; NumPy in the `dev` group for one Python reference.

**Spec:** `docs/superpowers/specs/modules/04-transfer-design.md` ("the design") and
`docs/superpowers/specs/2026-11-13-production-rebuild-design.md` (on `rebuild`: `docs/design/programme.md`). Owner
answers: `specs/modules/owner-answers.md` (A1, A5, A8, A10, A58, A64, A65). Revisions of this plan are listed in
`2026-11-14-rebuild-04-transfer-revisions.md` beside it, never in this file.

## Global Constraints

- `AGENTS.md` and `docs/glossary.md` on the branch are the authority for names, comments, structure, tests, the gate and
  the commit rule; the dispatch text (`docs/superpowers/sdd/dispatch-template.md`) carries the git rules and the words
  to keep out. Nothing here repeats them except the points that bit earlier modules.
- **The design's section 3 is the contract.** A task implements the declarations of the sections it names exactly.
  Design 4 "From the grid as built", 5.2, 5.8 and 6 bind every task. Where this plan decides what the design left open
  it says "Plan decision"; the hand-over lists them.
- **Files.** `src/fluidity/transfer/`. Unit tests beside their header (`<header>.test.cc`, `.gpu.test.cc`,
  `.no_gpu.test.cc`, `.<topic>.test.cc`), hand-written input, at most 50 ms in debug. Functional tests in
  `tests/transfer/<what it exercises>.test.cc` (`TIER functional`, `_on_gpu` for a GPU one) at the sizes this plan gives
  (at most 60 s in release, within the 1,800 s debug timeout; nobody cuts a size). Shared test code in `testing/`,
  library `fluidity_transfer_test_support`. Private headers: `failure_mapping.h` and `transfer_arrays.h` (CPU only),
  `particle_input_check.h`, `same_side_weights.h`, `face_sums.h`, `linear_fit.h`, `velocity_fit.h`, `fill_face.h`,
  `on_processor_views.h`, `transfer_buffers.h`, `<operation>_steps.h`, `<operation>_gpu.h`. `grid_at_particle.h` is a
  public shared header (the types, then `ComputeGridAtParticle`): the GPU step and `MixParticleVelocity` use it.

- **Gate.** Stage, run `uv run python tools/check_commit.py`, then commit: `--speed quick` while working (exit 3, never
  the gate), `commit` before each commit, `full` before a push; nine steps (format, rules, message, cpu debug, cpu
  release, tidy, paper, proof, cuda). The proof step runs only in a worktree with the Lean project
  (`FluidiTy-rebuild`, where "Before you start" runs it); elsewhere run the others with `--only`; the coordinator runs
  all nine at landing. Never `git stash`.
- **Git.** Work is local on `rebuild`; one push at the module end after the `full` gate (Task 29), CI read once per
  push; no pull request; `main` and other remote branches are never touched. No AI trailer; each commit gets its session
  note (`tools/add_session_note.py`), never pushed. A commit with device code ends with `GPU: compiled, not run`. `main`
  is Y-up: read it with `git show main:<path>`; rotate with `R = rows {1,0,0},{0,0,-1},{0,1,0}` (`v' = R v`, `M' = R M
  R^T`).
- **Implementer warnings.** (1) A local must not reuse a namespace constant's or an outer local's name (MSVC C4456 to
  C4459 reached CI twice). (2) No `std::vector` range `insert`, `assign` or range constructor (`_HAS_EXCEPTIONS=0`):
  `resize` and an indexed loop. (3) Never `memcmp` a struct with padding: compare field by field. (4) A paper source
  line must not start with `=`, `-`, `+` or `N.`. (5) Keep the dispatch template's kept-out words out of every name.
- **Errors.** `TransferError` has 13 values and ends `kInternalFault`, `kOutOfMemory`. Every failure of particles, grid
  and base is mapped in `failure_mapping.h` only (`ToTransferFailure`). A state no input produces is `kInternalFault` in
  every build, listed under `Fails:`, with a test that reaches it through a private form.
- **Failure contract.** A failed stage writes no output value and sets its output's `step_try` to 0. The failure
  reported is the first by pass (5.2), then the lowest stable particle id or `FacePlaceIndex` over all counted
  materials, never the first in grouped order; on the GPU an integer minimum on `ToTransferFailureKey(pass,
  id_or_face)`, never thread timing.
- **Material sets and order (design 5.2, 5.8).** A stage reads particles of counted materials only and records the set's
  `MaterialSetKey`. One face sum: source blocks in increasing block index; per block a partial from zero, fed material
  by material (ascending `material_index` among the counted), each in grouped order (cell place, then id); the partials
  added in block order from zero. A cell sum: one running sum, counted materials ascending, then grouped order.
  `cell_begin` counts from `group_begin[b]`.
- **Fields, not bytes (Ruling 7, design 3).** "Identical" means every field equal, a double to the bit, as field words
  (`ToFieldWords`, Task 8), padding excluded; tests are named `_SameFields`; digests are taken from field words. A stage
  writes every unused slot with its fixed empty value (`SidesAtFace::side[k]` past `count`: `{0, kNoPlate}`;
  `GridSnapshot::filled` past the sides reaching: `{{0, kNoPlate}, 0.0, kNotNeeded}`). A null `plate_side` reads as `{0,
  kNoPlate}`, a null `ingredient_fractions` as fraction 1.
- **Inputs.** Design 3 "contracts common to the stages" and 5.2 step 1 give the order of the checks (mask, grid
  versions, `BuildFieldsToRead` once per counted material, `CheckGrouping(..., GroupingSettings{})`,
  `CheckParticleInput`) and the version rules (`kWrongGridVersion`, `kWrongStageOrder`). A stage never reads
  `size_level`: a particle belongs to the cell `FindCellAt` gives at its exact position.
- **Tolerances** are design 7's (the per-row column, and "GPU tests": GPU against CPU with `CheckWithinTolerance`, the
  CPU value the reference). `eps` is `std::numeric_limits<double>::epsilon()`, `M` the sum of `|contribution|`, `U` the
  largest speed of the test, `h` the cell width.
- **GPU.** `AGENTS.md` "Structure" governs (two halves, `RunOnCallStatus`, thin loops over `<name>_steps.h`, working
  buffers only in `TransferBuffers`, no floating-point atomics). A `cpu` functional test runs each steps header over
  every thread block and thread in launch order and in reverse (`grid/testing/thread_replay.h`). Each device task
  measures the frame of its GPU functions (`-Xptxas=-v`, as `adjust_particle_count_gpu.cu`), writes it in the header,
  and adds a `kDriverStack` entry when it is above the default. Every `gpu` test writes a result digest.
- **Test scenes** are transfer's own (Task 7); particles' support is reused, not extended. Ids come from add order and
  cannot be chosen.


## Before you start

On branch `rebuild` in `/Users/tychota/Documents/Code/openSource/FluidiTy-rebuild`: Foundation, contact, grid and
particles are built (particles complete at `cd569b97`, plus the fix commits of the ledger). Prove it, in a worktree with
the Lean project (`--speed full` runs the proof step):

```bash
cd /Users/tychota/Documents/Code/openSource/FluidiTy-rebuild && uv run python tools/check_commit.py --speed full
```

Expected: exit code 0. Built names this plan consumes are in `src/fluidity/{particles,grid,contact,base}/*.h`,
`base/testing/base_support.h` (`fluidity_base_testing`) and `particles/testing/particles_support.h`
(`fluidity_particles_test_support`).

## Review Focus

1. **A particle exactly on a cell side, a face plane or a size step:** the face-side weight must equal the particle-side
   weight bit for bit. Pinned: Task 16 `ParticleOnCellBoundary_ConservesMass`.
2. **An uncounted material holding bad values** must not be read by any pass. Pinned: Task 26
   `ParticleOfSetANeverAddsToSetB`.
3. **Rank loss at every radius with ties:** equidistant sources go to the lower `FacePlaceIndex`. Pinned: Task 19
   `CoplanarSources_CopiesNearest`.
4. **A fill whose sources lie in another range, and a batch whose border is read-only.** Pinned: Task 19
   `SaveGridBeforeForces, SplitIntoTwoRanges_SameFields`; Task 17 `ParticlesToGrid, SplitIntoTwoRanges_SameFields`.
5. **A stage handed the output of a failed or older stage.** Pinned: Task 23 `AfterFailedSnapshot_IsWrongStageOrder`.
6. **The lowest id is not the first in grouped order.** Pinned: Task 11 `LowestIdWins_NotFirstInIndexOrder`.

---

### Task 0: `ParticlesTry::material_count()`

**Kind:** definition. **Review:** Opus: (1) does a test tell the number of materials from the number holding particles?
(2) which plausible wrong implementation do the tests accept? **Needs:** none. **Touches:**
`src/fluidity/particles/particles_try.h`, `particles_try_cpu.cc`, `particles_try.test.cc`.

**Brief:**
- Design sections: design 04 section 4 "Particles" assumes the accessor; design 03 section 3.3 does not list it, so the
  coordinator adds `[[nodiscard]] std::size_t material_count() const;` there when this task lands (a planning commit,
  ledger line): the design reads as built while later tasks run.
- Consumes, checked: `Particles::material_count()` (`particles.h:97`); how `ParticlesTry::particle_count` reaches its
  particles (`particles_try_cpu.cc`).
- Decided: a `const` accessor with the docstring pattern of `particle_count`; `Requires:` the try is not moved from
  (assert). No GPU half, no new error.
- Tests, unit, `cpu`: `ParticlesTry, MaterialCount_IsTheMaterialsOfTheParticles` (`BuildSixMaterials()`: 6 with no
  particle and still 6 after 3 particles are added to material 2 only; a `Particles` of the first two: 2);
  `MaterialCountAfterCommit_IsUnchanged` (6 on a second try).
- If the design is wrong: stop BLOCKED with the call that cannot reach the particles.

- [ ] Failing tests; implement; gate; commit. Subject: `Let a particles try tell how many materials it has`.

### Task 1: Method paper: same-side weights, face sums, snapshots, fits, mixing, order, material sets

**Kind:** numerics. **Review:** Opus: (1) does each step of the three procedures match design 5.2, 5.4, 5.6? (2)
recompute the worked two-partial sum and the free-fall argument by hand; (3) which wrong reading of the pseudocode would
a newcomer make? **Needs:** none. **Touches:** `docs/method-paper/fluidity-method.typ`, `docs/glossary.md`.

**Brief:**
- Design sections: 1, 5.1 to 5.8, 6 (order, border rule), 8, 9, 11.1, 11.3, 11.4.
- Decided: section `<sec-transfer>` after the particles section, one subsection per design 5.1 to 5.8 and 6, each with
  the equation and procedure labels design 8 lists, written with `-` (design 8 writes `:`): `<sec-same-side-weights>`,
  `<sec-particles-to-grid>` (`<proc-particles-to-grid>`: 1 check inputs, 2 per particle and axis the three sums, 3 per
  face the ordered visit and four sums, 4 value kind and velocity), `<sec-grid-snapshots>` (free fall with `(1 -
  own_motion_kept) g step_duration`), `<sec-filled-faces>` (`<proc-fill-face>`: 1 source faces, 2 fit at radii 2, 3, 4,
  3 nearest source, solid velocity or failure, 4 solid correction), `<sec-grid-to-particles>`
  (`<proc-grid-to-particles>`: 1 check inputs, 2 nearby faces and weights, 3 each face read directly or filled in both
  snapshots, 4 weighted means, spread, exact change, 5 the grid's spread inverse and the two products, 6 `mu`
  correction, 7 reason and own motion), `<sec-mix>` (old `0.99 e` and `0.99 e^2` as the two shares),
  `<sec-fixed-order>` (a worked example of two block partials), `<sec-material-sets>`. Notation rows and citations
  ([1] Jiang 2015, [2] Ding 2020, [3] Hu 2018, [4] Fei 2021, [18] Stomakhin 2014, from `references.typ`) as design 8.
  Glossary: material set, source face, filled face, own motion, weight sum, sides reaching, grid-only reason, before
  forces, after pressure; "never say" from design 9. The text says the exact change equals a linear
  field's gradient only where `mu` is constant, and that `S <= 0` is an error.
- Tests: the gate's `paper` step.

- [ ] Write; gate; commit. Subject: `Describe how velocity moves between particles and grid`.

### Task 2: Method paper figures for transfer

**Kind:** mechanical. **Review:** Sonnet, scoped to: each figure shows what design 8 lists; labels resolve; no overlap.
**Needs:** Task 1. **Touches:** `docs/method-paper/figures/same_side_weights.typ`, `grid_snapshots.typ`,
`filled_face.typ`, `fixed_order.typ`, `docs/method-paper/fluidity-method.typ`.

**Brief:**
- Design sections: 8 (figures), 5.1 to 5.4. Load `drawing-with-cetz`; use `figure_style.typ`.
- Decided: the four figures design 8 lists, `<fig-same-side-weights>`, `<fig-grid-snapshots>`, `<fig-filled-face>`,
  `<fig-fixed-order>`; each is cited from its subsection and its caption states the one thing to see.
- Tests: the `paper` step (no page overflow).

- [ ] Draw; compile and look; gate; commit. Subject: `Draw the transfer figures`.

### Task 3: Errors, settings, material sets and the failure mapping

**Kind:** mechanical. **Review:** Sonnet, scoped to: the 13 values and order, the `ToName` strings, the key rule, the
bad-input magnitudes, the asserted size, every line of design 3's mapping table against the test's table, that
`material_index` is dropped, that `kNone` asserts. **Needs:** Task 1. **Touches:**
`src/fluidity/transfer/transfer_error.h`, `transfer_message.h`, `transfer_message.cc`, `transfer_settings.h`,
`material_set.h`, `material_set.cc`, `failure_mapping.h`, `transfer_message.test.cc`, `material_set.test.cc`,
`failure_mapping.test.cc`, `transfer_error.shared.gpu_compile.test.cu`, `transfer/CMakeLists.txt` (new), root
`CMakeLists.txt` (`add_subdirectory(src/fluidity/transfer)`), `tests/CMakeLists.txt`, `tests/transfer/CMakeLists.txt`
(new, comment only).

**Brief:**
- Design sections: 3 (`TransferError`, `TransferFailure`, `ToMessage`, `ToName`, `material_set.h`, `transfer_settings.h`
  with `kMaxSidesAtFace = 2`, `kFillRadiiInCells{2.0, 3.0, 4.0}`, `kFillPivotTolerance = 1e-10`; the spread's floor is
  `grid::kMinPivotShare`, never declared again; last paragraph and its mapping table), 5.8, 6 (`failure_mapping.h`),
  11.17, 11.20.
- Consumes, checked: `grid::FacePlaceIndex`, `grid::kNoIndex` (`grid/grid_ids.h`), `Axis`; `particles::ParticlesFailure`
  (`error`, `material_index`, `particle_id`, `magnitude`), `grid::GridFailure` (`error`, `cell`, `magnitude`),
  `BufferError` (`base/buffer.h`), `RunOnError` (`base/run_on.h`); the pattern of `particles/particles_error.h`.
- Decided: `transfer_error.h` is shared (no `<expected>`); the rest is CPU only. Plan decision: `TransferFailure`
  members default to `kNone`, 0, `kNoIndex`, `Axis::kX`, 0, and `static_assert(sizeof(TransferFailure) == 32)` (another
  size: stop BLOCKED). `kInternalFault`'s message says the fault is in FluidiTy and asks for a report with the scene. No
  `0.99`, no "energy". `failure_mapping.h`: overloads `ToTransferFailure` of a `ParticlesFailure` (keeps `particle_id`
  and `magnitude`), a `GridFailure` (drops `cell`, keeps `magnitude` for `kOutOfMemory`), `(BufferError, std::uint64_t
  bytes_asked)` and `(RunOnError)`; `kNone` is never passed (assert); a value outside every enumerator gives
  `kInternalFault`.
- Tests, unit (not the row `BadMaskOrWrongSet_IsReported`, Task 26): `TransferError, EveryValue_HasNameAndMessage` (13
  names unique; `kOutOfMemory` is value 12; `kWrongMaterialSet` is `wrong_material_set`); `ToMaterialSetKey`:
  `LiquidAndGas_KeyIsLowestCountedAndCount` ({0,1,1,0}, 4: {1, 2}), `LengthNotMaterialCount_IsBadInput` (3 entries, 4
  materials: magnitude 3), `EntryTwo_IsBadInput` ({1,2,0}: magnitude 1), `AllZero_IsBadInput`; `CheckMaterialSets`:
  `DisjointAndComplete_Succeeds`, `MaterialInTwoSets_IsBadInputForLowest` ({1,1,0},{0,1,1}: 1),
  `MaterialInNoSet_IsBadInputForLowest`; `ToTransferFailure, EveryOtherModuleError_MapsAsSection3` (one hand-written
  table of every enumerator but `kNone` of the three enums and `RunOnError`; rejects `kSizeMismatch` sent to
  `kBadInput`, grid `kRunOnCallFailed` sent to `kInternalFault`, `kRunMemoryTooSmall` sent to `kRunOnCallFailed`); a
  `no_gpu` `gpu_compile` test of the shared headers.

- [ ] Failing tests; implement; gate; commit. Subject: `Add the errors, settings, material sets and failure mapping of
      transfer`.

### Task 4: folded into Task 3 (the failure mapping; the number stays)

### Task 4a: A grid value that can be made empty, and the grid's Cholesky made public

**Kind:** definition. **Review:** Opus: (1) is the default-made state the moved-from state in every member? (2) does
any accessor assume a buffer? **Needs:** none. **Touches:** `src/fluidity/grid/grid_values.h`, `grid_values.test.cc`,
`nearby_face_weights.h` (comment only).

**Brief:**
- Design sections: design 02 section 3 (Ruling 14: it writes `CellValues() = default;`; the line gains "in code the
  constructor is on `GridValues`", and a line makes `CholeskyInverse` and `ComputeCholeskyInverse` public).
- Consumes, checked: `GridValues` (`grid_values.h:64-135`: only a private `explicit GridValues(Buffer<Value>)` and a
  move constructor today); `CellValues` and `FaceValues` are aliases of `GridValues<Value, kPlacesPerBlock>`
  (`grid_values.h:138-143`) and inherit its constructors; `Buffer`'s default state and `run_on()` (`base/buffer.h:152`);
  the `Owns:` list of `nearby_face_weights.h:87-92`.
- Decided: a public `GridValues() = default;` (the default member initialisers of `grid_version_` and `block_count_`,
  `grid_values.h:131-133`, give the moved-from state): room 0, `block_count()` 0, `grid_version()` `{0}`, the `run_on()`
  of a default `Buffer`. Transfer's empty `filled_from_solved` is such a value (Task 5). In `nearby_face_weights.h`,
  `CholeskyInverse` and `ComputeCholeskyInverse` move from "this header's own functions and the tests of the grid only"
  to the public `Owns:` list, and the two "For this header's own functions only" comments (`:533`, `:554`) are dropped
  (comment change; Task 14 calls the inverse the grid uses).
- Tests, unit: `GridValues, DefaultMade_IsEmptyAndMovable` (design row; a default-made `FaceValues<double>` and
  `CellValues<double>`: room 0, `block_count()` 0, `grid_version()` `{0}`; a built value moved into one gives the built
  value's room, binding and contents; a CPU value moved from reads as the default-made one, since `Buffer`'s move keeps
  `run_on()` and a GPU value would not). Rejects: a default constructor that allocates (room not 0), and a move
  assignment into an empty value that keeps its old binding.

- [ ] Failing tests; implement; gate; commit. Subject: `Let a grid value be made empty`.

### Task 5: The arrays transfer reads and writes, and their builders

**Kind:** integration. **Review:** Opus: (1) does a failed builder leave its pieces in the `RunMemory` block? (2) are
the asserted sizes those of the stored elements? (3) which plausible wrong implementation do the tests accept?
**Needs:** Task 3, Task 4a. **Touches:** `src/fluidity/transfer/solids_at_faces.h`, `grid_from_particles.h`,
`grid_snapshot.h` (types), `cells_from_particles.h` (types), `grid_at_particle.h` (types), `on_processor_views.h`,
`transfer_arrays.h`, `transfer_arrays_cpu.cc`, `transfer_arrays.test.cc`, `transfer_arrays.no_gpu.test.cc`,
`transfer/CMakeLists.txt`.

**Brief:**
- Design sections: 3 (`SolidsAtFaces`, `FaceValueKind`, `SidesAtFace`, `GridFromParticles`, `GridTime`, `FillKind`,
  `FilledVelocity`, `GridSnapshot`, `CellsFromParticles`, `GridOnlyReason`, `GridAtParticle`, the builders,
  `FilledFromSolved`), 5.8 (memory), 6 (GPU layout), 11.15, 11.16.
- Consumes, checked: `grid::BuildFaceValues`, `BuildCellValues`, `ApplyGridVersion` (`grid/grid_values.h`), the
  default-made `grid::FaceValues` (Task 4a), `BuildBuffer(RunOn, size, RunMemory&)`, `contact::PlateSide`,
  `contact::SolidVelocitySample`.
- Decided: types as design 3; `FillKind` has `kNoSolvedSource` (Ruling 12). `transfer_arrays.h` (CPU only) declares
  `BuildSolidsAtFaces`, `BuildGridFromParticles`, `BuildGridSnapshot` (taking `FilledFromSolved`),
  `BuildCellsFromParticles`, `ToSolidsAtFacesOnProcessor` and `ToGridSnapshotOnProcessor`; the unit tests are named
  after it. Plan decision: `GridOnlyReason`, `kGridOnlyReasonCount` and `GridAtParticle` (types only here; Task 22 adds
  `ComputeGridAtParticle`) live in the public shared `grid_at_particle.h`, which `grid_to_particles.h` and
  `mix_particle_velocity.h` include, because the shared `MixParticleVelocity` needs the enum and `grid_to_particles.h`
  is CPU only. Views `SolidsAtFacesOnProcessor { const std::uint8_t* outside_solid; const contact::PlateSide* side;
  const contact::SolidVelocitySample* solid_velocity; double time; }` and `GridSnapshotOnProcessor` (the same pointers
  for the snapshot's arrays, `filled_from_solved` null when empty). Asserted sizes: `PlateSide` 8, `SidesAtFace` 20,
  `FilledVelocity` 24, `GridAtParticle` 200. An empty `filled_from_solved` is a default-made `grid::FaceValues`.
- Tests, unit, `cpu`: `TransferArrays, ElementSizes_AreThePlannedOnes`; `BuildGridFromParticles, OnCpu_HasRoomAndNoTry`
  (8 blocks: room 8, `step_try` 0), `ZeroBlocks_IsBadInput`; `BuildGridSnapshot, NotKept_LeavesFilledFromSolvedEmpty`,
  `Kept_AllocatesIt`; `BuildCellsFromParticles, ThreeIngredients_HoldThreePerCellPlace` (8 blocks: 1,536 doubles);
  section 7 `BuildGridSnapshot, RunMemoryOnePieceShort_IsOutOfMemory` (release builds; 256 B block, 8 blocks); `no_gpu`:
  `BuildGridFromParticles, OnGpuWithoutAGpu_IsRunOnCallFailed`. Rejects: a `filled_from_solved` allocated for
  `kNotKept`; an element size that differs from the asserted one.
- If Task 4a has not landed: stop BLOCKED (grid's files are not changed here).

- [ ] Failing tests; implement; gate; commit. Subject: `Add the arrays transfer reads and writes`.

### Task 6: The working buffers and the memory estimate

**Kind:** integration. **Review:** Opus: (1) do the estimate's bytes equal the bytes the builders hand out, entry by
entry? (2) which plausible wrong implementation do the tests accept? **Needs:** Task 5. **Touches:**
`src/fluidity/transfer/transfer_buffers.h`, `transfer_buffers_cpu.cc`, `transfer_memory_estimate.h`,
`transfer_memory_estimate.cc`, `transfer_status_record.h` (shared, fix round), `transfer_buffers.test.cc`,
`transfer_memory_estimate.test.cc`, `transfer_status_record.shared.gpu_compile.test.cu` (fix round),
`transfer/CMakeLists.txt`.

**Brief:**
- Design sections: 3 (`TransferBuffers`, `BuildTransferBuffers`, `BuildTransferMemoryEstimate`), 5.8 "Memory per extra
  set", 6 (GPU layout), 11.12 to 11.16.
- Consumes, checked: `MemoryEstimateEntry`, `ComputeRunMemoryBytes` (`base/memory_count.h`, `run_memory.h`).
- Decided: `TransferBuffers` holds, one piece each, `3 x grid::NearbyFaceSums` per particle (168 B), one 8 B offset per
  material and a status record. Plan decision: `TransferStatusRecord { std::uint64_t failure_key;
  std::array<std::uint64_t, kGridOnlyReasonCount> particle_count_by_reason; std::uint64_t face_count_from_particles;
  face_count_too_few_particles; }` (72 B). **`sizeof` is the authority (Ruling 15; the figures are design 04 5.8 and
  6):** one entry per array, named `transfer: <what>: <member>`, bytes from `sizeof`, copies = sets (`filled from solved
  sources`: sets minus sets without a solve). `GridAtParticle` is the step's entry.
- Tests, unit, `cpu`: `BuildTransferBuffers, OnCpu_HasTheAskedCounts`, `ZeroMaterials_IsBadInput`,
  `ZeroParticles_IsBadInput`; `BuildTransferMemoryEstimate, OneSetWithSolve_PerBlockIs59856Plus512PerIngredient` (1
  block, 64 cell places, 240 face places, I = 3: 59,856 + 1,536), `SetWithoutSolve_LeavesOutFilledFromSolved` (2 sets, 1
  without: face bytes per block `2 x (61 + 67 + 67) x 240 + 48 x 240`), `NearbyFaceSumsBuffers_Is168BytesPerParticle`;
  section 7 `BuildTransferBuffers, IntoRunMemory_HandsOutExactlyTheEstimate` (2 sets, one without solve, 3 ingredients,
  2 materials, 1,000 particles, 1,000 blocks; every builder of Tasks 5 and 6 into one CPU `RunMemory`:
  `handed_out_bytes() == reserved_bytes()`; report its debug time at hand-in: it zero-fills about 110 MB once).
  Rejects: packed sizes (52 and 86 B per face).

- [ ] Failing tests; implement; gate; commit. Subject: `Add the transfer working buffers and memory estimate`.

### Task 7: Test scenes

**Kind:** integration. **Review:** Opus: (1) do ids follow add order through add, group and the flag write? (2) does
each grid have the block count the test says? (3) which plausible wrong implementation do the tests accept? **Needs:**
Task 0, Task 6. **Touches:** `src/fluidity/transfer/testing/transfer_scenes.h`, `transfer_scenes.cc`,
`transfer_scenes.test.cc`, `transfer/CMakeLists.txt` (library `fluidity_transfer_test_support`, LINKS
`fluidity_particles_test_support fluidity_grid_testing fluidity_base_testing`).

**Brief:**
- Design sections: 3 (contracts common to the stages), 5.1 (`same_side`), 6, 7 (setups).
- Consumes, checked: `particles::BuildTestParticles`, `SplitMix64`, `ComputeNextUnitDouble`, `kTestSeed`,
  `kTestGridCellBlocks`, `kTestMaxParticleCount`, `AddParticles`, `GroupParticlesByBlock`, `BuildFieldsToChange`,
  `grid::BuildTestGrid`, `contact::ToSolid`, `Plate`, `FlatSolid`, `ComputeSolidVelocitySample`,
  `ComputeDistanceToSolid`.
- Decided, in `fluidity::transfer` (every later task uses these names):
  - Grids, each `(RunOn)`, room `kTestGridCellBlocks`: `BuildUniformGrid` (width 0.1, origin 0, cells 0..11 per axis, 27
    blocks; complete neighbourhoods in `[0.3, 0.9)`), `BuildSizeStepGrid` (biggest width 0.2, two levels; level-0 cells
    for `x` in `[0, 0.8)`, level-1 (0.1 m) for `x` in `[0.8, 1.6)`; `y`, `z` in `[0, 0.8)`; 10 cell blocks, 9 of them
    with active cells (as built, Task 7)),
    `BuildOneLayerGrid` (width 0.1, `x`, `y` cells 0..11, `z` cell 5 only: 3 x 3 x 1 = 9 blocks).
  - Solids: `kPlateId = 7`; `PlateAtX(x)` a `contact::Solid` from `ToSolid` of a `Plate` at rest, centre `{x, 0.6,
    0.6}`, normal `{1,0,0}`, half thickness 0.01, large enough to cut the domain; `PlateAtY(y)` centre `{0.8, y, 0.6}`,
    normal `{0,1,0}`; `ObliqueFloor()` a `FlatSolid` through `{0.6, 0.6, 0.25}`, normal `{0.6, 0, 0.8}`.
    `ApplySolidsAtFaces(SolidsAtFaces&, grid, std::span<const contact::Solid>, double elapsed)`: per face
    `ComputeSolidVelocitySample` (search distance twice the face's cell width), `outside_solid` 0 when a solid's
    `ComputeDistanceToSolid` is at most 0, `side` from `ComputeSolidVelocitySample`'s `side`, `time = elapsed`;
    `ApplySolidsAtFacesByFunction(..., function(position, axis))` for hand-made sides.
  - `ParticleSpec { position; velocity; fitted_velocity_change; mass; rest_volume (default mass / 1000); volume_ratio =
    1; std::optional<ParticleSizeLevel> size_level (default: the level of its cell); plate_side; ingredient_fractions;
    springy_deformation; flags (default kCarriesFittedChange | kHasOwnMotion); material_index }`;
    `BuildSceneMaterials(std::span<const SceneMaterialKind>)` (`kLiquidWithPlateSide`, `kPlainLiquid` without
    `plate_side`, `kMixtureOfThree`, `kSpringySolid`, `kGasMarkers`; ids from 1); `SceneParticles {
    std::unique_ptr<particles::TestParticles> owner; particles::ParticlesTry particles_try; }` (owner first, so the try
    dies first) and `BuildSceneParticles(RunOn, grid, specs, materials)`: one `AddParticles` per material, materials
    ascending, specs in listed order (ids from 1 in that order), then `GroupParticlesByBlock`, then
    `BuildFieldsToChange(kFlags)`; a material's limit is `kTestMaxParticleCount` or its spec count when larger;
    `RunOn::kGpu` gives `kRunOnCallFailed` until Task 18. `ApplyVelocityToParticle(scene, grid, id, Vec3)` and
    `ApplyPositionToParticle(...)` write one value after grouping through `BuildFieldsToChange` over `all_blocks()`.
  - `BuildCloud(int count, Vec3 low, Vec3 high)`: `low + (high - low) u` from `SplitMix64{kTestSeed}` and
    `ComputeNextUnitDouble`, x, y, z in turn, mass `0.125e-3` kg, one spec each.
  - `SceneArrays { std::unique_ptr<RunMemory> run_memory; TransferBuffers transfer_buffers; SolidsAtFaces
    solids_at_start, solids_at_end; GridFromParticles grid_from_particles; GridSnapshot before_forces, after_pressure;
    CellsFromParticles cells_from_particles; }` and `BuildSceneArrays(RunOn, const particles::Particles&, grid,
    ingredient_count, FilledFromSolved)`: a `RunMemory` of the estimate for one set plus the two `SolidsAtFaces`, arrays
    bound with `grid::ApplyGridVersion`. `BuildGridFromParticlesByFunction(grid, solids, function(position, axis))`: a
    hand-made `GridFromParticles` (velocity, kind, `sides_reaching`, `step_try` 1) for snapshot tests.
- Tests, unit, `cpu`: `BuildUniformGrid, Has27Blocks`; `BuildSizeStepGrid, HasTwoLevelsAndNineBlocks`;
  `BuildOneLayerGrid, Has9Blocks`; `ApplySolidsAtFaces, PlateAtX_XFacesOnThePlaneAreInsideTheSolid` (X faces at 0.6:
  `outside_solid` 0; at 0.5 `kAgainstNormal`, at 0.7 `kAlongNormal`); `BuildCloud, TwoCalls_SamePositions` (8
  particles); `BuildSceneParticles, TwoMaterials_IdsFollowAddOrderAndGroupByCellThenId` (6 specs, 2 materials: ids 1..6
  in add order, ascending inside a cell place); `ApplyVelocityToParticle, AfterGrouping_KeepsTheGrouping`
  (`CheckGrouping`, limit 0, passes).

- [ ] Failing tests; implement; gate; commit. Subject: `Add the scenes the transfer tests share`.

### Task 8: Field words for the outputs

**Kind:** mechanical. **Review:** Sonnet, scoped to: word counts per type, that padding is never read, that every empty
slot is read, that places that are not face pieces are skipped. **Needs:** Task 7. **Touches:**
`src/fluidity/transfer/testing/transfer_scenes.h`, `transfer_scenes.cc`, `transfer_scenes.test.cc`.

**Brief:**
- Design sections: 3 (the paragraph on "identical" and `ToFieldWords`), 7 row `ToFieldWords,
  PaddingDiffers_FieldsEqual`, 11.22.
- Consumes, checked: `particles::ToFieldWords` (`particles_support.h`), `grid::ReadValues`, `FacePieceKind`.
- Decided: overloads `std::vector<std::uint64_t> ToFieldWords(...)`: `SidesAtFace` (5 words: two sides as plate id and
  side, then `count`), `FilledVelocity` (4: plate id, side, bits of `velocity`, `kind`), `TransferFailure` (5),
  `GridAtParticle` (26: 24 double bit patterns, reason, flag), (the result types' overloads: Tasks 16, 22); and,
  taking the grid and a `grid::CellBlockRange`, `GridFromParticles`, `GridSnapshot` (all `filled` slots),
  `CellsFromParticles`, `SolidsAtFaces`: every face place (cell place) of the range's blocks in index order, skipping
  `kNotAPiece`, each member in declaration order, read to the CPU first.
- Tests, unit: `ToFieldWords, PaddingDiffers_FieldsEqual` (two each of `GridAtParticle`, `SidesAtFace`,
  `FilledVelocity`, `TransferFailure` with equal fields and padding 0x00 and 0xFF; two `SidesAtFace` and `filled`
  entries with count 1 and one slot past it written by a stage: equal words including the empty slots; one changed
  field: different words).

- [ ] Failing tests; implement; gate; commit. Subject: `Compare transfer outputs by field, not by byte`.

### Task 9: `MixParticleVelocity`

**Kind:** mechanical. **Review:** Sonnet, scoped to: the hand numbers, `used_grid_only` for each reason,
`static_assert`. **Needs:** Task 5. **Touches:** `src/fluidity/transfer/mix_particle_velocity.h`,
`mix_particle_velocity.test.cc`, `transfer/CMakeLists.txt`.

**Brief:**
- Design sections: 3 (`MixInputs`, `MixResult`, `MixParticleVelocity`), 5.7.
- Consumes, checked: `GridOnlyReason` (`grid_at_particle.h`, Task 5), `PerParticleVelocity`
  (`base/per_particle_velocity.h`).
- Decided: shared header, `FLUIDITY_CPU_AND_GPU constexpr`; `for_next_step = grid + kept * own`, `for_this_step = grid +
  travel * own`; a reason other than `kNone` forces both shares to 0 and `used_grid_only` is true exactly then.
- Tests, unit: `MixParticleVelocity, Example_MatchesHandNumbers` (grid {1,0,0}, own {0.2,0,0}, kept 0.5, travel 0.25:
  `{1.1,0,0}`, `{1.05,0,0}`, exact, plus `static_assert`); `Reason_GivesGridVelocityAndFlag` (each of the five reasons,
  shares 1 and 1: both velocities equal grid, flag true); `TravelShareIndependentOfKept` (kept 0, travel 1:
  `for_this_step = grid + own`, `for_next_step = grid`). Rejects: one share used for both.

- [ ] Failing tests; implement; gate; commit. Subject: `Add the velocity mixing formula`.

### Task 10: Which particles reach a face, and the order of its sum, stated per particle

**Kind:** definition. **Review:** Opus: is the reference independent of the rule (no `FindCellsNearFace`, no
`cell_begin`) and is the rule complete (size steps both ways, a block side, a particle on a cell's low side, uncounted
materials)? Which smaller set does each checker accept? **Needs:** Task 7, Task 8. **Touches:**
`src/fluidity/transfer/testing/face_visit_reference.h`, `face_visit_reference.cc`, `face_visit_reference.test.cc`,
`transfer/CMakeLists.txt`.

**Brief:**
- Design sections: 5.2 step 3 with its order paragraph and Invariants, 6 ("Ranges and border"), design 4 "From the grid
  as built" (gathered where `FindCellAt` puts it; the face form cannot know the mask), 5.8.
- Consumes, checked: `grid::FindNearbyFaces`, `ComputeNearbyFaceWeights`, `ToMaskOfAll`, `FindCellAt`
  (`grid/nearby_face_weights.h`, `find_cell_at.h`); `SplitMix64`, `kTestSeed`, `BuildUniformGrid` (Task 7).
- Decided: `ReferenceParticle { id; material_index; position; plate_side; contribution }`, `FaceVisit { id[];
  contribution[]; source_block[]; material_index[]; cell_place[]; }`; `BuildFaceVisitReference(const
  grid::GridTables&, std::span<const ReferenceParticle>, grid::FacePlaceIndex)`: for every counted particle run the
  readers from the particle
  (`FindNearbyFaces` at its exact position, the face's axis, `ToMaskOfAll`); it reaches the face when the face is listed
  with weight above 0; the result is sorted by (block of the particle's cell, material, cell place, id) by one flat
  `std::sort`. `ComputeOrderedSumReference(const FaceVisit&)`: a plain running sum per source block, then the block sums
  in block order, no `TreeSum`. `FindFirstFaceVisitDifference(expected, actual_ids)` in words. Plan decision (a number
  search, so it sits with the reference): `enum class SumOrder { kCellMajorInBlock, kMaterialMajorAcrossFace,
  kMergedIdInsideOneMaterial, kOnePartialPerBlockAndMaterial, kOneRunningSumAcrossBlocks, kMaterialThenGrouped }` (the
  orders design 7's `TwoCountedMaterials_...` row must tell apart; the last is the contract) and
  `ComputeSumInOrder(const FaceVisit&, SumOrder)`. Every material-0 id is below every material-1 id, so an order that
  merges materials by id is the same as material by material; the old `kMergedIdOrder` is dropped for that reason. Each
  order in one line (partials are running double sums started at zero; `place` is the cell place; every per-block
  order adds its block partials in block order, as the contract does):
  - `kMaterialThenGrouped` (the contract): per block, partial fed material ascending, inside a material (place, id);
    block partials added in block order.
  - `kCellMajorInBlock`: per block, key (place, material, id); a place's two materials alternate. Breaks the partial
    of every block.
  - `kMaterialMajorAcrossFace`: across the face, key (material, block, place, id); one partial per material over all
    blocks, then the material partials added. Breaks both the block partials and the material order inside a block.
  - `kMergedIdInsideOneMaterial`: per block, material ascending, inside a material by id alone (place ignored). Breaks
    the partial only where ids of one material interleave across its places.
  - `kOnePartialPerBlockAndMaterial`: per block, one partial per material, the material partials then added. Breaks
    the running sum inside each block.
  - `kOneRunningSumAcrossBlocks`: key (block, material, place, id), one running sum for the whole face, no block
    partials. Same additions as the contract in the same order; breaks only where the second block's start would be
    added to the first block's sum instead of to its own zero.
  A face sum is `weight x mass x velocity`, so the search fixes the inputs: mass 1 kg and, by particle in add order (the
  ids `BuildSceneParticles` gives: 1 to 12, materials ascending, so every material-0 id is below every material-1 id),
  `velocity.x` = `kTwoCountedMaterialsVelocityX` = `{1e16, 1, -1e16, 1, 1e16, -1e16, 1, 1, 1, 1e16, 1, -1e16}`. A seeded
  search (`SplitMix64{kTestSeed}`, at most 100,000 trials) over positions on `BuildUniformGrid` for the row's shape (12
  particles, ids 1 to 6 material 0 and 7 to 12 material 1, two source blocks, and in each block the same two cell places
  hold particles of both materials;
  the ids of one material interleave across its places by add order: the higher id in the earlier place) finds a face
  where the six sums are pairwise different and records the positions, materials and face as
  `kTwoCountedMaterialsParticles`, `kTwoCountedMaterialsFace`, beside
  `kTwoCountedMaterialsVelocityX`. None found: stop BLOCKED with the best trial.
- Tests, unit, hand scenes: uniform grid, a particle at `{0.53, 0.47, 0.61}` reaches the 27 faces of each axis around
  it; a particle exactly on `x = 0.5` and one `nextafter` below it: lists by hand from the cell `FindCellAt` gives each;
  size-step grid, particles at `x = 0.75` and `x = 0.84` (as built: at 0.85 the plane x 1.0 is exactly 1.5 widths away)
  either side of the size step: lists by hand from the face lattice, face pieces of both sizes; order: ids 4, 2, 9 over
  two cell places and two blocks give the visit listed by
  hand. Each checker names the fault for five wrong visits built by hand: touching cells only, cells one size level
  bigger skipped, a block's particles merged by id, cell-major order, an uncounted material kept;
  `TwoCountedMaterialsScene_SixOrdersAreDifferent`.
- If the rule is wrong or incomplete: stop BLOCKED with the grid, the face, the particle and the two sets.

- [ ] Reference, checker and tests; gate; commit. Subject: `State which particles reach a face and in what order`.

### Task 11: Same-side weights, the input check and the per-particle sums

**Kind:** numerics. **Review:** Opus: (1) trace a particle beside `PlateAtX(0.6)` through the mask and show the three
identities hold; (2) which failure does a call with two bad particles report? (3) which plausible wrong implementation
do the tests accept? **Needs:** Task 7. **Touches:** `src/fluidity/transfer/same_side_weights.h`,
`particle_input_check.h`, `same_side_weights.test.cc`, `particle_input_check.test.cc`, `transfer/CMakeLists.txt`.

**Brief:**
- Design sections: 5.1, 5.2 steps 1 and 2, 3 (common contracts), 6 (shared formula headers), 11.21.
- Consumes, checked: `grid::FindNearbyFaces`, `NearbyFaceMask`, `ComputeNearbyFaceWeights`, `ToNearbyFaceSums`,
  `NearbyFaceSums`; `particles::ParticleFields`, `kCarriesFittedChange`; `SolidsAtFacesOnProcessor`.
- Decided (private, shared, `FLUIDITY_CPU_AND_GPU`): `grid::NearbyFaceMask FindSameSideFaces(const
  grid::NearbyFaceList&, const SolidsAtFacesOnProcessor&, contact::PlateSide)` (a bit stays when `outside_solid` and the
  face's side equals the particle's); `ParticleSums { grid::NearbyFaceSums axis[3]; }` and `ParticleSums
  ComputeParticleSums(const grid::GridTables&, Vec3 position, contact::PlateSide, const SolidsAtFacesOnProcessor&,
  TransferError*, Axis*)` (weight sum at or below 0 on an axis: `kNoFaceOnSameSide`, axes in X, Y, Z order);
  `TransferError CheckParticleInput(const particles::ParticleFields&, std::size_t first_index, std::size_t end_index,
  TransferFailure*)`: per particle position finite, `velocity.for_next_step` finite, the fitted change finite when
  `kCarriesFittedChange`, `mass >= 0`; `magnitude` is the first offending value (a vector: its first non-finite
  component). Plan decision, because grouped order is not id order: it reports the failing particle with the lowest id
  in the range. `ComputeParticleSums` has one impossible state: a position outside the grid, or any grid error from
  `FindNearbyFaces` or `ComputeNearbyFaceWeights` (a stage checks grouping first, so no input reaches it): result
  `kInternalFault` (the shared header cannot use `ToTransferFailure`, which is CPU only).
- Tests, unit, `cpu`: section 7 `CheckParticleInput, BadValues_AreBadInputLowestIdFirst` (hand-made range; mass -1,
  mass NaN, a non-finite fitted change, velocity, position, each alone, then two bad particles; ids ascending) and
  `LowestIdWins_NotFirstInIndexOrder` (id 9 at index 0 and id 4 at index 1, both bad: id 4); `ComputeParticleSums`:
  `InteriorParticle_WeightSumIsOneAndMeanZero` (`{0.53,0.47,0.61}`, 4 eps), `BesidePlate_NormalisedWeightsSumToOne` (x
  0.57, `PlateAtX(0.6)`, 4 eps), `BesidePlate_WeightChangesSumToZero` (16 eps / h),
  `BesidePlate_CentredOffsetsHaveZeroMean` (16 eps h), `WrongSideOfPlate_IsNoFaceOnSameSideOnX` (side `kAlongNormal` at
  x 0.55), `PositionOutsideGrid_IsInternalFault` (private form, `Fails: kInternalFault`);
  `FindSameSideFaces, MaskKeepsOnlySameSideOutsideTheSolid`. Rejects: a mask that tests the side only; a check
  that reports the first index.

- [ ] Failing tests; implement; gate; commit. Subject: `Add the same-side weights and the particle input check`.

### Task 12: The ordered face sum

**Kind:** numerics. **Review:** Opus: (1) trace the `TwoCountedMaterials` face through partials and block order; (2)
does `sides_reaching` record a particle with positive weight and another side? (3) which plausible wrong implementation
do the tests accept? **Needs:** Task 10, Task 11. **Touches:** `src/fluidity/transfer/face_sums.h`, `face_sums.test.cc`,
`tests/transfer/face_sums_against_visit_reference.test.cc`, `tests/transfer/CMakeLists.txt`.

**Brief:**
- Design sections: 5.2 steps 3 and 4 with the order paragraph, 5.8 rule 7, 6, 3 (`SidesAtFace`, `FaceValueKind`).
- Consumes, checked: `grid::FindCellsNearFace`, `grid::ComputeFaceWeight` (face form), `ToAxis`; Tasks 10, 11.
- Decided (private, shared): `FaceContribution { mass; momentum; force; weight; }` and `FaceContribution
  ComputeFaceContribution(const grid::FaceWeight&, Axis, double mass, Vec3 velocity, const Mat3* fitted_velocity_change,
  const Mat3* internal_force_per_area, double rest_volume)` (the fitted term only with a non-null matrix, the force term
  only with a matrix); `FaceSumsInputs { const particles::ParticleFields* fields (one per material); counted_count;
  const std::uint32_t* counted_material_index (ascending); const grid::NearbyFaceSums* particle_sums (index
  `(material_offset[m] + i) * 3 + axis`); const std::uint64_t* material_offset; SolidsAtFacesOnProcessor solids; const
  Mat3* const* internal_force_per_area; double min_weight_sum_at_face; }` and `FaceSums ComputeFaceSums(const
  grid::GridTables&, grid::FacePlaceIndex, const FaceSumsInputs&, TransferFailure*)`: steps 3 and 4 (mass, momentum,
  force, weight_sum, velocity, kind, `SidesAtFace`; a third side: `kTooManySidesAtFace`).
- Tests, unit, `cpu`: `ComputeFaceContribution, NoFittedChange_MomentumIsMassTimesVelocity`;
  `InternalForce_IsMinusRestVolumeTimesRowDotWeightChange` (rest volume 2e-3, row x `{1,2,3}` Pa, change `{4,5,6}` 1/m:
  -0.064); `ComputeFaceSums, FaceWithOneParticle_EqualsItsContribution`, `ThirdSide_IsTooManySidesAtFace`,
  `TwoBlockPartials_AreAddedInBlockOrder` (block 0 `{1e16}`, block 1 `{-1e16, 1}`: the contract gives 0, one running sum
  gives 1, since `-1e16 + 1` rounds to `-1e16`). Functional, `cpu`: `ComputeFaceSums,
  EveryFace_MatchesTheVisitReference`: `BuildSizeStepGrid` with `PlateAtY(0.4)`, 200 particles `BuildCloud(200,
  {0.1,0.1,0.1}, {1.5,0.7,0.7})` plus the side and step positions of Task 10's scenes, and the uniform grid with 200
  particles in `[0.2, 1.0)^3`: every face's mass and momentum equal `ComputeOrderedSumReference` to the bit. Rejects: a
  visit of the touching cells only; id order across a block.

- [ ] Failing tests; implement; gate; commit. Subject: `Add the ordered face sum shared by both processors`.

### Task 13: The least-squares fill fit and the fitted-change product

**Kind:** numerics. **Review:** Opus: (1) trace one streamed row into the triangle and column pivoting on coplanar
offsets; (2) why a ratio to the largest pivot, and why the 4x4 triangle gives the pivots of all the rows; (3) which
plausible wrong implementation do the tests accept (no pivoting, an absolute tolerance, a cap on the sources, the `4 /
cell_width` factor)? **Needs:** Task 3. **Touches:** `src/fluidity/transfer/linear_fit.h`, `velocity_fit.h`,
`linear_fit.test.cc`, `velocity_fit.test.cc`, `transfer/CMakeLists.txt`.

**Brief:**
- Design sections: 5.4 step 2 (the streamed form of Ruling 16), 5.6 (the two products), 2
  (`liquid_boundary_transfer_math_3d.h:34-144`), 3 (constants).
- Consumes, checked: `kFillPivotTolerance`, `Vec3`, `Mat3`.
- Decided (private, shared), no cap on the number of sources: `LinearFitAccumulator { double upper_triangle[4][4];
  double right_side[4]; }` (20 doubles, zero at the start); `ApplyFitSource(LinearFitAccumulator&, Vec3
  offset_in_cell_widths, double value)` rotates the row `[1, offset | value]` into the triangle by Givens rotations,
  column by column; `LinearFit { double value; Vec3 change; bool has_full_rank; }` and `LinearFit SolveLinearFit(const
  LinearFitAccumulator&)`: a column-pivoted QR of the 4x4 triangle gives the same pivots as one of all the rows (exact
  arithmetic); a pivot below `kFillPivotTolerance` times the largest is rank loss. An array overload
  `SolveLinearFit(const Vec3*, const double*, int count)` feeds the sources in order, for tests. `velocity_fit.h`: `Vec3
  ApplySpreadInverse(const Mat3& inverse_weighted_spread, Vec3 weighted_offset_value_sum)`, the row `spread^-1 (sum n_f
  u_f rc_f)` of 5.6 used for both snapshots; the spread and its inverse come from the grid
  (`NearbyFaceWeights::inverse_weighted_spread`, Task 22), never from a second Cholesky (`velocity_fit.h` holds the
  product only, design 04 6).
- Tests, unit, `cpu`: `SolveLinearFit`: `ExactLinearData_IsReproduced` (12 offsets, value `0.5 + {2,-1,0.5} . offset`,
  1e-13), `CoplanarOffsets_LosesRank` (all z = 0), `FourPointsInGeneralPosition_HasFullRank`,
  `RowOrderPermuted_SameValueWithin1e-15`, `HandValue_TwoOffsetsPerAxis` (offsets plus and minus 1 on each axis, values
  1, 3, 2, 4, 0, 6: value 8/3, change {-1, -1, -3}), `ManySources_SameAsAllSources` (design row: 125 non-linear sources,
  the 5^3 offsets strictly inside radius 3 of a uniform grid, then 343 for radius 4, fed to the fit directly, against a
  dense column-pivoted QR of all rows in the test, 1e-13 U; a version that keeps the first 64 sources differs).
  `ApplySpreadInverse`: `InverseFourIdentity_ScalesByFour` (exact), `DiagonalInverse_HandProduct` (diag {1, 2, 4}, sum
  {1, 1, 1}: {1, 2, 4}).

- [ ] Failing tests; implement; gate; commit. Subject: `Add the least-squares fill fit and the fitted-change product`.

### Task 13a: The gate runs the Python reference tests

**Kind:** mechanical. **Review:** Sonnet, scoped to: one pytest process per test file of `reference/` at any depth, the
unchanged-tools skip counts `reference/`, nothing changes without the folder. **Needs:** none. **Touches:**
`tools/check_commit.py`, `tools/check_commit_test.py`, `AGENTS.md` (the rules step's text, lines 585-590).

**Brief:**
- Design sections: none (Ruling 13, owner). Consumes, checked: `tools_test_commands` (`tools/check_commit.py:765`, a
  flat `glob("*_test.py")` of `tools/` at `:768`), `affects_tools_tests`, `TOOLS_TEST_FOLDERS` (`:192`, the folders
  whose change counts as an input; the rules step's help text at `:66-75` lists it); the tests around
  `check_commit_test.py:1236-1327`; `AGENTS.md:585-590` ("the pytest suite of `tools/`", the folders that defeat the
  quick skip).
- Decided: the rules step's pytest list also holds one command per `*_test.py` or `test_*.py` file found by `rglob`
  under `reference/` when that folder exists (run from the repository root; Task 14's file is one folder down, in
  `reference/transfer/`); `reference` joins `TOOLS_TEST_FOLDERS`, so a changed path under it counts as an input of the
  tools tests and the unchanged-skip does not hide them; the help text and `AGENTS.md` say so. At quick speed the step
  is left out while no input changed (`check_commit.py:72-75`); a changed `reference/` file now runs it, which is the
  third test.
- Tests: `test_the_rules_step_runs_one_pytest_for_each_reference_test_file` (the first test puts one file in a
  subfolder, `reference/transfer/x_test.py`, which a flat glob misses), `..._runs_none_without_the_folder`,
  `test_a_changed_reference_file_defeats_the_unchanged_skip`.

- [ ] Failing tests; implement; gate; commit. Subject: `Run the Python reference tests in the commit gate`.

### Task 14: Python reference for the two fits

**Kind:** numerics. **Review:** Opus: (1) is the reference independent of the hand-written QR and Cholesky? (2) does a
nearly rank-deficient case discriminate? (3) which plausible wrong implementation do the tests accept? **Needs:** Task
13, Task 13a, Task 4a. **Touches:** `reference/transfer/least_squares.py`, `reference/transfer/least_squares_test.py`,
`tests/transfer/data/least_squares_cases.txt`, `tests/transfer/fits_against_exact_reference.test.cc`,
`tests/transfer/CMakeLists.txt` (no `pyproject.toml` change).

**Brief:**
- Design sections: 7 ("Python reference"), 5.4 step 2, 5.6.
- Consumes, checked: `grid::ComputeCholeskyInverse` (public from Task 4a, `grid/nearby_face_weights.h`),
  `SolveLinearFit`, `ApplySpreadInverse` (Task 13).
- Decided (Ruling 18, owner 2026-12-01; replaces the NumPy cases): `fill_fit(offsets, values)` and
  `fitted_change(weights, centred_offsets, values)` solved exactly with `fractions.Fraction` on the double inputs,
  rounded once to double; no NumPy, no new dependency. `write_cases(path)` writes 40 cases from
  `random.Random(20261114)`, one per line `kind count offsets... weights... values... expected...`, every number
  `float.hex`: 16 non-linear on lattice offsets (`sin(3 x) + y^2 - z`, 6 of them 65 to 343 sources, Ruling 16); 12
  spread cases from 3x3x3 quadratic stencils of one face axis with the particle 1e-3 to 1e-6 cells from a cell edge
  (layer weight share 1e-6 to 1e-12), half with an oblique plate dropping the far faces, two on a size-step stencil;
  12 fill cases of lattice sources on one plane plus one source a cell off it (full rank) and exactly flat sets (rank
  loss). Values are centred on their weighted mean for the spread (A114).
- Tests: Python `test_cases_file_is_current` (regenerate into `tmp_path`, equal text),
  `test_fill_fit_reproduces_linear_data`, `test_flat_lattice_set_loses_rank`. Functional, `cpu`, 40 cases:
  `SolveLinearFit, MatchesExactReference` and `ApplySpreadInverse, MatchesExactReference` (the case's spread inverted
  by the grid's `ComputeCholeskyInverse`, then the product, values centred) within `1e-9 U`; a case the reference
  ranks deficient loses rank in C++; a spread case whose share is at or below `grid::kMinPivotShare` is declined.

- [ ] Failing tests; write the reference and data; run both; gate; commit. Subject: `Check the two fits against an
      exact reference`. Body: the uncertainty it removes (design 7).

### Task 15: Which source faces a fill uses, stated per face

**Kind:** definition. **Review:** Opus: is the reference independent of the face search (no `BuildFaceSearch`) and is
the rule complete (size levels `l - 1`, `l`, `l + 1`, strictly inside the radius, same side, `outside_solid`,
`is_source`, radii 2, 3, 4)? Which smaller set does each checker accept? **Needs:** Task 7, Task 8. **Touches:**
`src/fluidity/transfer/testing/fill_sources_reference.h`, `fill_sources_reference.cc`, `fill_sources_reference.test.cc`,
`transfer/CMakeLists.txt`.

**Brief:**
- Design sections: 5.4 steps 1 to 3 and `is_source`, 6 ("Ranges and border": the snapshot border is the face search's
  block set), design 4 "Fills use the face search".
- Consumes, checked: `grid::ComputeFacePosition`, `ToAxis`, `ToSizeLevel`, `ComputeCellWidth` (`grid/grid_tables.h`).
- Decided: `SourceFace { face; offset_in_cell_widths }`; `BuildFillSourcesReference(const grid::GridTables&, const
  SnapshotFacts&, grid::FacePlaceIndex face, contact::PlateSide side, double radius_in_cell_widths)`: loop over every
  face of the grid; keep it with the axis of `face`, a size level within one of the face's own, `is_source`,
  `outside_solid`, side equal to `side`, and centre strictly within `radius x width` of the face's centre on each axis
  (width of the filled face's cell); sorted by `FacePlaceIndex`. `SnapshotFacts` is a plain struct of vectors the test
  writes. `FindFirstFillSourcesDifference(expected, actual)` in words; `FindNearestSourceReference(sources, face)`:
  nearest by centre distance, ties to the lower index.
- Tests, unit, hand scenes: uniform grid, an X face near the centre of `[0.3,0.9)^3`, radius 2 (0.2 m): faces of its
  axis closer than 0.2 on each axis are 3 along each axis, 27 in all (strict: a face exactly 0.2 away is out); the same
  with one side-B face removed; size-step grid, an X face at the step `x = 0.8`: sources of both size levels by hand
  from the face lattice. Each checker names the fault for five wrong sets: inclusive radius, different-side faces kept,
  `kTooFewParticles` face kept, same-size faces only, only faces of the start's block.
- If the rule is wrong: stop BLOCKED with the grid, the face, the radius and the two sets.

- [ ] Reference, checker and tests; gate; commit. Subject: `State which faces a filled face reads from`.

### Task 16: `ParticlesToGrid` on the CPU: values

**Kind:** numerics. **Review:** Opus: (1) trace one particle on a block side through passes 2 to 4: is its mass added
once? (2) recompute `WeightSumThresholds` by hand; (3) which plausible wrong implementation do the tests accept (mean
instead of normalised weights, the fitted term with the wrong sign, no `mu` correction)? **Needs:** Task 6, Task 7, Task
12. **Touches:** `src/fluidity/transfer/particles_to_grid.h`, `particles_to_grid_cpu.cc`, `particles_to_grid.test.cc`,
`tests/transfer/particles_to_grid_values.test.cc`, both `CMakeLists.txt`.

**Brief:**
- Design sections: 3 (`ParticlesToGridInputs`, `ParticlesToGridResult`, `ParticlesToGrid`, `GridFromParticles`), 5.1,
  5.2 with Invariants, 6 (CPU loop shape, ranges), 7 (the tests below).
- Consumes, checked: `BuildFieldsToRead`, `CheckGrouping`, `GroupingSettings`, `ComputeParticleSums`,
  `CheckParticleInput`, `ComputeFaceSums`, `ToTransferFailure`, `BuildSceneArrays`.
- Decided: Step 1 checks in this order the mask (5.8), the grid versions of every input array, `BuildFieldsToRead` per
  counted material, `CheckGrouping` (mapped), then `CheckParticleInput` over the counted materials (lowest id). Step 2
  writes `ParticleSums` to `TransferBuffers`. Steps 3 and 4 call `ComputeFaceSums` for each face place of the range in
  ascending `FacePlaceIndex`, skipping `kNotAPiece`; result counts are integer sums; one writer per face. A particle
  count above `max_particle_count()` or a material count above `material_count()` is `kBadInput`. `Fails:
  kInternalFault`: a grid error inside `ComputeParticleSums` in step 2 (Task 11), or a failure of another module in
  step 1 converted by `ToTransferFailure` (Task 3's mapping test); steps 3 and 4 reach cells through
  `FindCellsNearFace`, so the stage needs no cell of its own and has no `kInternalFault` branch of its own.
- As built Task 8: this task adds `ToFieldWords(ParticlesToGridResult)` to `transfer/testing/transfer_scenes.h` (the
  type did not exist at Task 8).
- Tests: section 7 rows with their setups, plus these sizes and plan additions. Unit, `cpu`: `ParticlesToGrid,
  InternalForce_AddsUpToZeroPerParticle` (a second case at `{0.57,0.5,0.5}` beside `PlateAtX(0.6)`; matrix entries in
  `[-1e3,1e3]` from `SplitMix64{kTestSeed}`, rest volume 1e-3), `WeightSumThresholds_SetValueKind` (one particle at
  `{0.55,0.55,0.55}`; X face (6,5,5)), plan-added `ParticleOnCellBoundary_ConservesMass` (Review Focus 1: particles
  exactly at `x = 0.5`, at `{0.5,0.5,0.5}`, at a face centre `{0.5,0.55,0.55}` and on the size step `x = 0.8`; 64 eps
  M), `MaskOfWrongLength_IsBadInput`, `OtherGridVersion_IsWrongGridVersion`, `CountAboveBufferLimit_IsBadInput` (the
  outside-grid state is Task 11's `ComputeParticleSums` test). Functional,
  `cpu`: `AnyCloud_ConservesMassAndMomentum` (size-step grid, `PlateAtY(0.4)`, `BuildCloud(200, {0.1,0.1,0.1},
  {1.5,0.7,0.7})`, velocities and fitted entries in `[-1,1]`), `ConstantVelocity_EveryFaceHasIt` (uniform, 400 particles
  in `[0.2,1.0)^3`, `U = sqrt(14)`), `LinearFieldCompleteNeighbourhood_IsReproduced` (uniform, 4,096 particles, 8 per
  cell at the centre plus and minus `w/4` in `[0.2,1.0)^3`, `a = {1,-2,3}`, B rows `{0.5,0.1,-0.2}`, `{0.3,-0.4,0.25}`,
  `{-0.1,0.2,0.6}`; faces with centre in `[0.4,0.8]^3`), `LinearFieldParticlesSizedToTheirCell_IsReproduced` (size-step
  grid, every cell with centre `x < 1.4`: 448 cells, 3,584 particles; faces with centre `x` in `[0.4,1.2]`, `y`, `z` in
  `[0.2,0.6]`), `CompleteNeighbourhood_ConservesAngularMomentum` (uniform, 50 interior particles, random `v` and C from
  the seed). Rejects: a linear-field test on equal-mass particles only.

- [ ] Failing tests; implement `<proc-particles-to-grid>` with `// Step N:` comments; gate; commit. Subject: `Move
      particle velocity to grid faces on the CPU`. New names: `ParticlesToGrid`, `ParticlesToGridInputs`,
      `ParticlesToGridResult`.

### Task 17: `ParticlesToGrid` on the CPU: order, failures and batches

**Kind:** integration. **Review:** Opus: (1) does the `TwoCountedMaterials` scene tell the six orders apart? (2) which
input reaches each failure, and is the lowest id reported? (3) are the batched run's border particles read-only? (4)
which plausible wrong implementation do the tests accept? **Needs:** Task 16. **Touches:** `particles_to_grid.test.cc`,
`tests/transfer/particles_to_grid_orders_and_failures.test.cc`, `tests/transfer/particles_to_grid_in_batches.test.cc`,
`tests/transfer/CMakeLists.txt`.

**Brief:**
- Design sections: 5.2 (order, passes), 5.8 rules 1 and 4, 6 ("Ranges and border", Ruling 1), 3 (failure contract), 7.
- Consumes, checked: `grid::BuildRanges`, `BuildRangeWithBorder`, `BuildGridPiece`, `GridPiece::grid()`, `range()`,
  `block_in_whole_grid()` (`grid/grid_piece.h`), `grid::TakeEmptyGridBuffers` (`grid/testing/grid_support.h`: the
  `GridBuffers&` `BuildGridPiece` takes), `particles::BuildTry`, `WriteParticleGroups` (`particle_groups.h`),
  `ApplyVelocityToParticle`, `ApplyPositionToParticle`, `ToFieldWords`, the Task 10 reference.
- Decided: materials 0 and 1 are `kLiquidWithPlateSide` unless stated; velocity failures write
  `+infinity` on x; the two bad particles are ids 5 and 12, 12 earlier in grouped order (cell place 0 against 40).
- Tests: section 7 rows with their setups, plus these. Unit: `NonFiniteVelocity_IsBadInputForLowestId` (`kBadInput`, id
  5, magnitude +infinity), `NoSameSideFace_IsReportedForLowestId` (ids 9 and 4: `kNoFaceOnSameSide`, id 4, `Axis::kX`),
  `ThreeSides_IsTooManySidesAtFace` (id 30 with side `{9, kAlongNormal}`: the lowest `FacePlaceIndex` reached by three
  sides), `ParticleMovedOneUlp_IsParticlesNotGrouped` (one `nextafter` on x after grouping),
  `NullPlateSide_ReadsAsNoPlate` (hand-made `SolidsAtFaces` by function: faces with `x >= 0.7` carry `{kPlateId,
  kAlongNormal}`, the rest `{0, kNoPlate}`; particles at `x` 0.5 to 0.62 of a `kPlainLiquid` against the same particles
  of a `kLiquidWithPlateSide` with explicit `{0, kNoPlate}`: every output field equal and the 0.7 faces not in the sums;
  a null read as "any side" fails). Functional, `cpu`: `TwoCountedMaterials_SumInMaterialThenGroupedOrder` (the scene
  Task 10 recorded: `kTwoCountedMaterialsParticles` with `kTwoCountedMaterialsVelocityX`, 1 kg each, and
  `kTwoCountedMaterialsFace`; the test keeps the self-check that the six `SumOrder` values differ at that face and
  fails if not), `StorageOrderChanged_SameFields` (scene B adds the cloud in a seeded shuffle of its
  cells, stable inside each cell: ids differ across cells and agree in order inside each, as design 7's row says),
  `RunTwice_SameFields`, `SplitIntoTwoRanges_SameFields` (Review Focus 4, Ruling 1: the size-step cloud of 200,
  `BuildRanges(grid, n)` with n = 5 (two ranges of the 10 blocks); each range with the two-layer piece (Ruling 21,
  coordinator, owner told, 2026-12-01: the range, `FindBorderBlocks(range, kTouchingCells)` and
  `FindBorderBlocks(that, kTouchingCells)`, in place of `BuildRangeWithBorder`; the stage gates a pass-2 failure on
  `ToCellBlockIndex(FindCellAt(...))` in `inputs.blocks`, the block the grouping already gives, which makes M5's
  comment "the batch that owns them computes the same values" true), a `GridPiece`, a loaded try
  (a second `BuildSceneParticles` owner with the same materials) by
  `WriteParticleGroups(loaded, piece, whole)`, `ParticlesToGrid` on the piece with its range; each face of the range
  equals the one-piece run through `block_in_whole_grid()`, by `ToFieldWords`). Two rows on the carried-sums geometry
  (a transfer scene with a particle in the touching layer that reaches a range face and a face in the layer beyond),
  `blocks` = the range: (1) fields equal to one piece, exact; (2) a particle in the outer layer placed so that in the
  piece it has no same-side face (its same-side faces lie outside the piece) while it has one in the whole grid: the
  batch succeeds and equals one piece. Row (2) fails on today's code, row (1) passes.
- If the design is wrong: stop BLOCKED with the grid, the range and the two field lists.

- [ ] Failing tests; fix what they show in `particles_to_grid_cpu.cc`; gate; commit. Subject: `Test the order, failures
      and batches of ParticlesToGrid`.

### Task 18: `ParticlesToGrid` on the GPU

**Kind:** device. **Review:** Opus: (1) does each thread write only its own particle or face, and is the first failure
an integer minimum? (2) how many bytes of stack does the face thread keep, and where is that written? (3) which
plausible wrong implementation do the tests accept? **Needs:** Task 17. **Touches:** `particles_to_grid_gpu.h`,
`particles_to_grid_gpu.cu`, `particles_to_grid_steps.h`, `particles_to_grid_cpu.cc`, `particles_to_grid.no_gpu.test.cc`,
`testing/transfer_scenes.h`, `transfer_scenes.cc`,
`tests/transfer/particles_to_grid_steps_in_every_thread_order.test.cc`,
`tests/transfer/particles_to_grid_on_gpu.test.cc`, `tests/transfer/CMakeLists.txt`.

**Brief:**
- Design sections: 6 (GPU scheme, layout, GPU functions), 3 (failure contract), 7 ("GPU tests").
- Consumes, checked: `ComputeLaunchSize`, `ApplyGpuFunction`, `CheckGpuWork`, `ToBufferError` (`base/gpu_launch.cuh`,
  `run_on_call.h`), `ApplyEveryThreadOfLaunch`, `ReadBuffer`; the GPU builder of
  `tests/particles/grouping_on_gpu.test.cc` (`BuildMaterialsOn`).
- Decided: one thread per counted particle for step 2 and per face place for steps 3 and 4; the counted material indexes
  come from the host mask as a short ascending list; the first failure is `atomicMin` of `ToTransferFailureKey(pass,
  id_or_face)` (`(pass << 56) | id_or_face`; an id or face at or above 2^56 is `kInternalFault`); only the status record
  comes back. Per-item functions in `particles_to_grid_steps.h`: `ApplyParticleSumsAt`, `ApplyFaceSumsAt`. This task
  makes the GPU particles builder: `BuildSceneParticles` accepts `RunOn::kGpu` (under `FLUIDITY_HAS_GPU`) as
  `BuildMaterialsOn` builds GPU particles, writing the flags with the slice-write helper that file uses (if flags cannot
  be written that way, stop BLOCKED).
- Tests: functional `cpu`: `ParticlesToGridSteps, EveryThreadBlockAndThread_SameFieldsAsCpu` (the scenes of Tasks 16 and
  17 and the failing ones; launch order and reverse; failure key reduced by a plain minimum). `no_gpu`:
  `ParticlesToGrid, GpuWithoutAGpu_IsRunOnCallFailed`. `gpu` (compiled): every scene of Tasks 16 and 17 through
  `RunOn::kGpu` within design 7's tolerances, `OnGpuRunTwice_SameFields`, `OnGpuStorageOrderChanged_SameFields`,
  `OnGpuSplitIntoTwoRanges_SameFields`, `OnGpuNonFiniteVelocity_ReportsTheCpuFailure` (`kBadInput`, id 5, as
  `ToFieldWords` of the `TransferFailure`).

- [ ] Failing tests; implement; gate; commit. Subject: `Move particle velocity to grid faces on the GPU`. Last line
      `GPU: compiled, not run`.

### Task 19: Filled faces and `SaveGridBeforeForces` on the CPU

**Kind:** numerics. **Review:** Opus: (1) trace one face of the plate scene through steps 1 to 4: which radius fits? (2)
does a tie go to the lower `FacePlaceIndex` whatever the search order? (3) which plausible wrong implementation do the
tests accept (a fit from the other side's sources, an inclusive radius)? **Needs:** Task 13, Task 15, Task 16.
**Touches:** `src/fluidity/transfer/fill_face.h`, `filled_velocity.h`, `grid_snapshot.h`, `grid_snapshot_cpu.cc`,
`grid_snapshot.test.cc`, `tests/transfer/grid_snapshot_fills.test.cc`, both `CMakeLists.txt`.

**Brief:**
- Design sections: 3 (`GridSnapshot`, `SaveGridInputs`, `SaveGridBeforeForces`, `ComputeFilledVelocity`), 5.3, 5.4,
  design 4 "Fills use the face search", 7.
- Consumes, checked: `grid::BuildFaceSearch`, `FindNextFace`, `SolveLinearFit`, `GridSnapshotOnProcessor`,
  `BuildGridFromParticlesByFunction`, the Task 15 reference, `grid::FindBorderBlocks`, `BuildGridPiece`,
  `TakeEmptyGridBuffers`. Port from `git show
  main:native/src/liquid_boundary_transfer_3d.cc` lines 186-307 and `main:native/include/fluidity/base/
  liquid_boundary_transfer_math_3d.h` lines 34-144, rotated to Z-up.
- Decided: private shared `FilledVelocity ComputeFill(const grid::GridTables&, const GridSnapshotOnProcessor&, const
  SolidsAtFacesOnProcessor&, grid::FacePlaceIndex, contact::PlateSide, const std::uint8_t* was_solved, TransferError*)`
  (`was_solved` null: every source counts and nothing found is `kFaceCannotBeFilled`; non-null: sources need
  `was_solved` and nothing found with no solid is `FillKind::kNoSolvedSource`, velocity 0, no error: Ruling 12);
  `ComputeFilledVelocity` calls it with null. Radii are in widths of the filled face's cell; "nearest" is by centre
  distance, ties to the lower `FacePlaceIndex`; step 4's other axes are fitted from the faces of those axes around the
  face by the same search and fit. `is_source` is 1 for `kFromParticles` and `kFromSolve` only. The stage copies
  `velocity` and `value_kind`, takes `side` and `outside_solid` from `inputs.solids`, and for each face and each side of
  `sides_reaching` writes `kNotNeeded` (the side reads the face directly) or the fill; every other slot is the empty
  value. An output of another set: `kWrongMaterialSet`.
- Tests: section 7 rows with their setups (hand-made `GridFromParticles`, uniform grid, `PlateAtX(0.6)` unless stated),
  unit, `TEST(SaveGridBeforeForces, ...)`: `LinearFieldAcrossPlate_FillIsExact`, `CoplanarSources_CopiesNearest` (Review
  Focus 3: the two nearest sources equidistant), `NoSourceButSolid_UsesSolidVelocity` (`ObliqueFloor()`, solid velocity
  `{0.1,0,0}`), `Nothing_IsFaceCannotBeFilled`, `SourcesAtThreeWidths_FitsAtSecondRadius` (sources at distances in
  `(2,3]` widths), `TooFewParticlesFace_IsNotASource`, `OutputOfAnotherSet_IsWrongMaterialSet` (masks `{0,1}` and
  `{1,0}`), `ComputeFilledVelocity, MatchesTheSavedFill`, `ComputeFill, FacePlacePastTheGrid_IsInternalFault` (the
  private form: `ComputeFill` checks that the place is below `block_count x 240` and its `FacePieceKind` is not
  `kNotAPiece`, and returns `kInternalFault` for either; the test calls it with a place past the grid and with a
  `kNotAPiece` place). Unit tests run the stage over the
  one block of the face under test, so the 50 ms rule holds by construction. Functional, `cpu`:
  `EveryFill_MatchesTheSourceReference` (the Task 15 scenes: the sources used equal the reference for every filled
  face), plan-added `SplitIntoTwoRanges_SameFields` (Review Focus 4: `BuildRanges(grid, 3)` on the size-step grid; each
  piece from `FindBorderBlocks` at `BorderWidth::kFourCellWidths` through `BuildGridPiece`, its `GridFromParticles`
  copied from the one-piece arrays through `block_in_whole_grid()`; equal to one call).

- [ ] Failing tests; implement `<proc-fill-face>` with `// Step N:`; gate; commit. Subject: `Save the grid before forces
      with its filled faces`.

### Task 20: `SaveGridAfterPressure` on the CPU

**Kind:** numerics. **Review:** Opus: (1) trace a face with `was_solved`, one without, and a far spray face through
`filled_from_solved`; (2) which plausible wrong implementation do the tests accept? **Needs:** Task 19. **Touches:**
`grid_snapshot.h`, `grid_snapshot_cpu.cc`, `grid_snapshot.test.cc`.

**Brief:**
- Design sections: 3 (`SaveGridAfterPressure`), 5.5 (as changed by Ruling 12), 5.4, 11.3, 7.
- Consumes, checked: Task 19's `ComputeFill`, `BuildGridSnapshot`.
- Decided: the stage calls `ComputeFill(..., was_solved)` for each face and side of `sides_reaching` as design 5.5
  says (Ruling 12; no `cell_was_solved` here), and nothing else new. A far spray face never fails the stage; null
  `was_solved` leaves `filled_from_solved` empty; a `before_forces` output is `kWrongStageOrder`.
- Tests, unit (the stage over the one block of the face under test), section 7 rows with their setups:
  `NoSolveForSet_EveryUsableFaceRead`, `SaveGrid..., ObliqueSolid_NoMotionThroughIt` (both snapshots; solid velocity
  `{0.1,0,0}` at time 0 and `{0,0,0.3}` at `step_duration = 0.01`),
  `FaceBeyondSolvedCells_ReachedBySolvedParticle_IsFilled` (the design row: a face touching no solved cell, solved
  sources within radius 2, an unsolved neighbour at 1e30: `kFitted` from the solved sources only, 1e-12 U), plus
  plan-added `SolvedNoValueFace_IsFromSolve`, `BeforeForcesSnapshotPassed_IsWrongStageOrder`,
  `FilledFromSolved_UsesSolvedSourcesOnly` (an unsolved 1e30 face inside the radius changes nothing),
  `FarSprayFace_IsNoSolvedSourceNotAFailure` (the stage-only half of Task 23's row: no solved face within 4 widths, no
  solid: success, kind `kNoSolvedSource`, velocity 0), `NoSolvedSourceButSolid_UsesSolidVelocity`. Rejects: a
  solved-only fill fed by unsolved sources; a stage that fails for a far spray face.

- [ ] Failing tests; implement; gate; commit. Subject: `Save the grid after pressure, filled from solved faces`.

### Task 21: Both snapshots on the GPU

**Kind:** device. **Review:** Opus: (1) does each thread write only its own face and side? (2) how much stack does the
fill thread keep, and where is it written? (3) which plausible wrong implementation do the tests accept? **Needs:** Task
20, Task 18. **Touches:** `grid_snapshot_gpu.h`, `grid_snapshot_gpu.cu`, `grid_snapshot_steps.h`,
`grid_snapshot_cpu.cc`, `grid_snapshot.no_gpu.test.cc`,
`tests/transfer/grid_snapshot_steps_in_every_thread_order.test.cc`, `tests/transfer/grid_snapshot_on_gpu.test.cc`,
`tests/transfer/CMakeLists.txt`.

**Brief:**
- Design sections: 6 (one thread per face for the fills), 3, 7 ("GPU tests").
- Decided: one grid-stride function over face places and sides calling `ApplyFillAt(...)` (copies the face's values,
  writes `ComputeFill`'s result, returns the failure key); key `ToTransferFailureKey(pass, place x kMaxSidesAtFace +
  side)` (as built: one fill thread per face place and side, a copy launch before it), `atomicMin`. Measure the fill
  function's frame, write it, add a `kDriverStack` entry if above the default.
- Tests: functional `cpu`: `GridSnapshotSteps, EveryThreadBlockAndThread_SameFieldsAsCpu` (every scene of Tasks 19 and
  20, `ComputeLaunchSize(face places x kMaxSidesAtFace)`, launch order and reverse). `no_gpu`: `SaveGridBeforeForces,
  GpuWithoutAGpu_IsRunOnCallFailed`, `SaveGridAfterPressure, GpuWithoutAGpu_IsRunOnCallFailed`. `gpu`:
  `OnGpu_MatchesCpu` for both stages on every scene, `OnGpuRunTwice_SameFields`, `OnGpuSplitIntoTwoRanges_SameFields`.

- [ ] Failing tests; implement; gate; commit. Subject: `Save both grid snapshots on the GPU`. Last line `GPU: compiled,
      not run`.

### Task 22: `GridToParticles` on the CPU: values

**Kind:** numerics. **Review:** Opus: (1) trace one particle on the size step through the grid's spread inverse and
the `mu` correction; (2) recompute `ExactChange_IsDerivativeOfInterpolant` at one point by hand; (3) which plausible
wrong implementation do the tests accept (the `4 / cell_width` factor, no `mu`, the first snapshot saved after the
force)? **Needs:** Task 9, Task 20. **Touches:** `src/fluidity/transfer/grid_at_particle.h` (adds the formula),
`grid_to_particles.h`, `grid_to_particles_cpu.cc`, `grid_to_particles.test.cc`,
`tests/transfer/grid_to_particles_values.test.cc`, both `CMakeLists.txt`.

**Brief:**
- Design sections: 3 (`GridToParticlesInputs`, `GridToParticlesResult`, `GridToParticles`), 5.3, 5.6, 5.7, 6, 7. Port
  from `main:native/src/mac_gather_3d_internal.h` lines 35-67, `liquid_boundary_transfer_3d.cc` lines 518-651 and the
  `mu` correction of `graded_mac_transfer_3d.cc` lines 524-560; never the `4 / cell_width` factor.
- Consumes, checked: `ApplySpreadInverse`, `grid::ComputeNearbyFaceWeights`, `NearbyFaceWeights`,
  `NearbyFaceFit::kFull`, `grid::ToMaskOfAll`, both snapshot views, `MixParticleVelocity`, `BuildFieldsToRead`.
- Decided: private shared `GridAtParticle ComputeGridAtParticle(const grid::GridTables&, const GridSnapshotOnProcessor&
  before, const GridSnapshotOnProcessor& after, const std::uint8_t* cell_was_solved, Vec3 position, contact::PlateSide,
  Vec3 velocity, std::uint8_t flags, TransferError*)`. Per axis all nearby faces (`ToMaskOfAll`); a face's value is the
  snapshot's `velocity` when read directly, else `filled[side]` (after pressure `filled_from_solved` for a particle
  whose cell has `cell_was_solved`, on a face without `was_solved`). The fit is the grid's:
  `ComputeNearbyFaceWeights(..., ToMaskOfAll(list))` per axis, `fit` other than `kFull` is `kSpreadNotInvertible`, the
  rows are `ApplySpreadInverse` of `inverse_weighted_spread` (the grid solves in cell widths and returns 1/m^2; the rows
  are in SI). A particle in a solved cell that reads a `kNoSolvedSource` face is `kFaceCannotBeFilled`
  (Ruling 12). Checks as Task 16 (mask, versions, `BuildFieldsToRead`, `CheckGrouping`, `CheckParticleInput`: one
  failure order for all stages). Reasons in enum order; with a reason `own_motion`, the fitted change and
  `carries_fitted_change` are 0, 0, false.
- As built Task 8: this task adds `ToFieldWords(GridToParticlesResult)` to `transfer/testing/transfer_scenes.h` (the
  type did not exist at Task 8).
- Tests: section 7 rows with their setups, plus: unit, `cpu` (over the one block holding the particle under test, for
  the 50 ms rule): plan-added `GridAtParticleSize_Is200Bytes`,
  `PrivateForm_PositionOutsideGrid_IsInternalFault` (`ComputeGridAtParticle`); `LinearField_VelocityAndFitExact` and
  `ExactChange_IsDerivativeOfInterpolant` on the four cases (uniform interior; size-step at `x = 0.85`; uniform at `x =
  0.04`; `PlateAtX(0.6)` at `x = 0.57` with fill; field `a + B x` of Task 16; central difference step `1e-6 h`).
  Functional, `cpu`: `SameSnapshots_ParticleVelocityComesBack` (200 interior particles),
  `FreeFall_GainsGravityOnceForAnyKeptShare` (uniform, 300 particles `BuildCloud(300, {0.3,0.3,0.3}, {0.9,0.9,0.9})`,
  all velocity `{0.3,-0.2,0.1}`, zero fitted change, `0.01 * -9.81` added to every `kFromParticles` Z face, kept 0, 0.5,
  1, travel 0; the control that saves the first snapshot after the force gains `(1 - kept) * -0.0981`, so the same test
  fails for the control).

- [ ] Failing tests; implement `<proc-grid-to-particles>` steps 1 to 7 with `// Step N:`; gate; commit. Subject: `Move
      grid velocity back to particles on the CPU`.

### Task 23: `GridToParticles` on the CPU: reasons, solved cells, masks and stage order

**Kind:** numerics. **Review:** Opus: (1) is each reason the first that applies, in enum order, with a particle for
each? (2) which plausible wrong implementation do the tests accept (an uncounted buffer written, a stale snapshot read)?
**Needs:** Task 22. **Touches:** `grid_to_particles.test.cc`, `grid_to_particles_cpu.cc`.

**Brief:**
- Design sections: 3 (`GridOnlyReason`, `GridToParticlesResult`), 5.6 (reasons), 5.5 (solved cells), 5.8, 3 (failure
  contract), 7.
- Decided: a snapshot with `step_try == 0`, a different `step_try` or another set is `kWrongStageOrder` or
  `kWrongMaterialSet`; buffers of uncounted materials are never touched.
- Tests: section 7 rows with their setups, unit, `cpu`: `EachReason_IsReportedAndCounted` (one particle per reason; the
  slot-only cases on `BuildOneLayerGrid`), `ParticleInSolvedCell_ReadsSolvedFacesOnly`,
  `SolvedParticleReadsNoSolvedSourceFace_IsFaceCannotBeFilled` (design row: `kFaceCannotBeFilled` with the lowest id,
  and the same particle moved to an unsolved cell succeeds), `SaveGridAfterPressure,
  FarSprayFaceWithNoSolid_Succeeds` (design row: the stage succeeds with `kNoSolvedSource` at the face, and
  `GridToParticles` succeeds for the spray particle in an unsolved cell), `SetMask_WritesOnlyCountedMaterials` (three
  materials, mask `{1,0,1}`, buffer 1 filled with `0xA5`), and plan-added `AfterFailedSnapshot_IsWrongStageOrder`
  (Review Focus 5: `after_pressure.step_try = 0`, then snapshots of tries 1 and 2).

- [ ] Failing tests; fix `grid_to_particles_cpu.cc`; gate; commit. Subject: `Report why a particle follows the grid
      only`.

### Task 24: `GridToParticles` on the GPU

**Kind:** device. **Review:** Opus: (1) does each thread write only its particle, and are the reason counts integer
sums? (2) how much stack does the particle thread keep? (3) which plausible wrong implementation do the tests accept?
**Needs:** Task 23, Task 21. **Touches:** `grid_to_particles_gpu.h`, `grid_to_particles_gpu.cu`,
`grid_to_particles_steps.h`, `grid_to_particles_cpu.cc`, `grid_to_particles.no_gpu.test.cc`,
`tests/transfer/grid_to_particles_steps_in_every_thread_order.test.cc`,
`tests/transfer/grid_to_particles_on_gpu.test.cc`, `tests/transfer/CMakeLists.txt`.

**Brief:**
- Design sections: 6 (one thread per particle), 3, 7 ("GPU tests").
- Decided: one grid-stride function over the counted materials' particles calling `ApplyGridAtParticleAt(...)` (writes
  `ComputeGridAtParticle`'s result, returns the failure key); reason counts are integer `atomicAdd`s in the status
  record. Measure the thread's frame (three axes; lists of 888 B, design 4 "GPU stack") and add the `kDriverStack`
  entry.
- Tests: functional `cpu`: `GridToParticlesSteps, EveryThreadBlockAndThread_SameFieldsAsCpu` (every scene of Tasks 22
  and 23, launch order and reverse). `no_gpu`: `GridToParticles, GpuWithoutAGpu_IsRunOnCallFailed`. `gpu`:
  `OnGpu_MatchesCpu` on every scene (reasons and counts exact), `OnGpuRunTwice_SameFields`.

- [ ] Failing tests; implement; gate; commit. Subject: `Move grid velocity back to particles on the GPU`. Last line
      `GPU: compiled, not run`.

### Task 25: `ComputeCellsFromParticles` on both processors

**Kind:** device. **Review:** Opus: (1) is each cell written by one thread in one fixed order by the function the CPU
loop calls? (2) can a gas marker reach the liquid set's sums? (3) which plausible wrong implementation do the tests
accept? **Needs:** Task 18, Task 16. **Touches:** `cells_from_particles.h`, `cells_from_particles_cpu.cc`,
`cells_from_particles_gpu.h`, `cells_from_particles_gpu.cu`, `cells_from_particles_steps.h`,
`cells_from_particles.test.cc`, `cells_from_particles.no_gpu.test.cc`,
`tests/transfer/cells_from_particles_steps_in_every_thread_order.test.cc`,
`tests/transfer/cells_from_particles_with_gas_markers.test.cc`, `tests/transfer/cells_from_particles_on_gpu.test.cc`,
both `CMakeLists.txt`.

**Brief:**
- Design sections: 3 (`CellsFromParticles`, `CellsFromParticlesInputs`, `ComputeCellsFromParticles`,
  `ComputeMixtureDensity`, `ComputeSensedVolumeRatio`), 5.8 rule 7, 5.2 (cell order), 11.9, 7.
- Decided: Plan decision: `ingredient_volume` is the current volume of each ingredient, `fraction * volume_ratio *
  rest_volume` (fraction 1 for a one-ingredient material), so a cell's row sums to `current_volume`;
  `ComputeMixtureDensity = mass / current_volume`, `ComputeSensedVolumeRatio = current_volume / rest_volume`, each 0 for
  a zero divisor; a cell with no particle of the set is all zeros. Same-bits promise (plan decision, stated in
  `cells_from_particles.h`): CPU and GPU give the same bits unless NaN, since each cell is one thread's plain `*` and
  `+` in one order, both sides compiled without contraction and both calling `ApplyCellSumsAt`. Checks as Task 16
  (`CheckParticleInput` first). `Fails: kInternalFault` as there.
- Tests: section 7 rows with their setups. Unit, `cpu`: `ComputeMixtureDensity, EmptyCell_IsZero` (also
  `static_assert`), `ComputeSensedVolumeRatio, HalfCompressed_IsHalf` ((0.5e-3, 1e-3): 0.5), `ComputeCellsFromParticles,
  TwoIngredients_RowSumsToCurrentVolume` (4 eps), `OneIngredientMaterial_SameAsFractionOne`. Functional, `cpu`:
  `GasMarkersLeftOut_LiquidSumsUnchanged` (uniform, liquid material 0 of 2 ingredients in `z < 0.6`, 400 particles, gas
  markers material 1 in the surface cells, 100 particles, mask `{1,0}`), plan-added `SplitIntoTwoRanges_SameFields`, the
  steps test over every thread (launch order and reverse). `no_gpu`: `GpuWithoutAGpu_IsRunOnCallFailed`. `gpu`:
  `OnGpu_EqualsCpuBitForBit` (`CheckSameBitsOrBothNaN` per value; field words to `WriteResultDigest`). Plan-added
  `PrivateForm_PositionOutsideGrid_IsInternalFault` (`ApplyCellSumsAt`). Rejects: `ingredient_volume` taken from the
  rest volume.

- [ ] Failing tests; implement; gate; commit. Subject: `Sum particle amounts per cell for each material set`. Last line
      `GPU: compiled, not run`.

### Task 26: The failure contract and the material sets across the stages

**Kind:** integration. **Review:** Opus: (1) trace a +infinity and a NaN position through `CheckGrouping` and the
explicit check in each call; (2) is an uncounted particle with 1e30 values ever read, and does the two-sets run equal
the separate runs in both set orders? (3) which plausible wrong implementation do the tests accept (a NaN accepted,
`kInternalFault` for a NaN, a key compared by index)? **Needs:** Task 23, Task 24, Task 25. **Touches:**
`tests/transfer/failures_across_stages.test.cc`, `material_sets_across_stages.test.cc`, `material_sets_on_gpu.test.cc`,
`tests/transfer/CMakeLists.txt`.

**Brief:**
- Design sections: 3 (failure contract, `step_try`, `MaterialSetKey`, `kWrongMaterialSet`), 5.2 pass 1, 5.8, 11.21, 7.
- Consumes, checked: the five stages, `ApplyPositionToParticle`, `ApplyVelocityToParticle`.
- Tests, functional, `cpu`, three particles each unless stated: `NonFinitePositionAfterGrouping_IsNeverAccepted` for
  `ParticlesToGrid`, `ComputeCellsFromParticles`, `GridToParticles`: +infinity gives `kParticlesNotGrouped` with that
  id, NaN gives `kBadInput` with that id (never success, never `kInternalFault`); `ParticlesToGrid,
  FailedCall_SetsStepTryToZero` (the +infinity velocity of Task 17, then `SaveGridBeforeForces` with that output:
  `step_try` 0, `kWrongStageOrder`). Section 7 rows with their setups and these sizes: `MaterialSets,
  TwoSetsApart_SameFieldsAsSeparateRuns` (uniform; set A liquid (material 0) in `[0.1,0.4)^3`, 300 particles; set B a
  springy block (material 1) with internal force from `SplitMix64{kTestSeed}` and the `PlateAtX(0.9)` side in `[0.8,1.1)
  x [0.1,0.4)^2`, 200 particles; masks `{1,0}`, `{0,1}`; both set orders; keys compared by material),
  `ParticleOfSetANeverAddsToSetB` (Review Focus 2: 200 particles each, interleaved in the same cells on both sides of
  `PlateAtX(0.6)`; A's values times 1e30 and a third side `{9, kAlongNormal}` for one A particle),
  `BadMaskOrWrongSet_IsReported` (material 1 in two sets and material 3 in none). `gpu`:
  `OnGpuTwoSetsApart_SameFieldsAsSeparateRuns`, `OnGpuParticleOfSetANeverAddsToSetB` (GPU against GPU; field words to
  `WriteResultDigest`).

- [ ] Write the tests (the failure tests pass on arrival; a failure is a finding for the owning task); gate; commit.
      Subject: `Test failures and material sets across every transfer stage`.

### Task 27: folded into Task 26 (material sets across the stages; the number stays)

### Task 28: Comparison with the values the proof of concept's tests expect

**Kind:** mechanical (comparison only: no separate review). **Needs:** Task 24, Task 26. **Touches:**
`src/fluidity/transfer/testing/transfer_main_comparison_cases.h`, `tests/transfer/formulas_main_comparison.test.cc`,
`tests/transfer/CMakeLists.txt`.

**Brief:**
- Design sections: 7 "Comparison with the proof of concept" (the cases, values and left-out list; it keeps main's
  3.0 for the nearest fallback), 2 (rotation).
- Decided: as particles Task 7, `main` is never built, run or checked out; the cases are data read with `git show
  main:<path>` from `main`'s own tests with the values they expect, rotated to Z-up; supporting evidence only. The
  header says per case where `main` writes the value and that `main` was not built, and lists each case the new rules
  cannot express with its reason. No plate case left: stop BLOCKED with the list.
- Tests, functional, `cpu`: `MainComparison, GatherCases_MatchTheValuesMainExpects` (within `1e-12 |value| + 1e-12
  scale`), `PlateCases_MatchTheValuesMainExpects` (`1e-9 U`).

- [ ] Write the header and the test; gate; commit. Subject: `Compare transfer formulas with the values main's tests
      expect`.

### Task 29: Comment pass, hand-over and push

**Kind:** mechanical. **Review:** Sonnet, scoped to: the files changed by three or more tasks, the `docs/gpu-runs.md`
entry, the as-built list. **Needs:** every task. **Touches:** files of `src/fluidity/transfer/` changed by three or more
tasks, `docs/gpu-runs.md`, `tools/check_rules_allowed_names.txt` (the stage names, if the rules check asks), the
module's design copy under `docs/design/`.

**Brief:**
- Reread each file changed by three or more tasks (`particles_to_grid_cpu.cc`, `grid_snapshot_cpu.cc`,
  `grid_to_particles_cpu.cc`, `face_sums.h`, `transfer_scenes.h`) as a C++ programmer new to fluids; fix comments only;
  fold each change into the commit that owns the line. No pass over `testing/` and tests.
- Report what was delivered differently from the design, section by section: every "Plan decision" of this plan. The
  coordinator brings the design to as-built from it.
- `docs/gpu-runs.md`: the transfer entry, "compiled, not run": the `gpu` test programs (one ctest entry each, with their
  tests and a total), the GPU files that compile, the `no_gpu` programs, "What to look for in the first run".
- Run the gate at `--speed full` on the tip; push `rebuild`; read CI once for that head and report it.

- [ ] Comment pass; hand-over files; full gate; commit(s); push; read CI. Subject of the hand-over commit: `Record
      transfer as compiled for the GPU and not run`.

## For later modules (not tasks of this plan)

- Batches border guard (design 11 3.7, Rulings 1 and 9) and internal force in the border (Ruling 11): the batches and
  step plans own their rows. Transfer's side is Task 17 `SplitIntoTwoRanges_SameFields` and Task 16's read of
  `internal_force_per_area` of border particles.
- Deep liquid without particles (A64, not in the first version, not a done-criterion; formerly Task L1,
  `kFromGridOnlyRegion` read as a source): owned by the grid-only group of
  `2026-11-14-rebuild-11-cell-resize-and-batches.md`, with the row `SaveGrid...,
  GridOnlyRegionFace_IsASourceAndKeepsItsKind`.

## Coverage: every section 7 test of design 04 and the task that owns it

| Section 7 test | Task |
|---|---|
| `ParticlesToGrid`: `AnyCloud_...`, `ConstantVelocity_...`, two `LinearField...`, `InternalForce_...` | 16 |
| `ParticlesToGrid`: `...ConservesAngularMomentum`, `WeightSumThresholds_SetValueKind` | 16 |
| `ParticlesToGrid`: `StorageOrderChanged_...`, `SplitIntoTwoRanges_...`, `RunTwice_...`, `NonFiniteVelocity_...` | 17 |
| `ParticlesToGrid`: `NoSameSideFace_...`, `ThreeSides_...`, `ParticleMovedOneUlp_...`, `TwoCountedMaterials_...` | 17 |
| `ParticlesToGrid, NullPlateSide_ReadsAsNoPlate` | 17 |
| `NonFinitePositionAfterGrouping_IsNeverAccepted` (three calls) | 26 |
| `ParticlesToGrid, FailedCall_SetsStepTryToZero` | 26 |
| `CheckParticleInput, BadValues_AreBadInputLowestIdFirst` | 11 |
| `ComputeCellsFromParticles`: `OneIngredientMaterial_...`, `GasMarkersLeftOut_...` | 25 |
| `ToTransferFailure, EveryOtherModuleError_MapsAsSection3` | 3 |
| `ToFieldWords, PaddingDiffers_FieldsEqual` | 8 |
| `SaveGridBeforeForces, LinearFieldAcrossPlate_FillIsExact` | 19 |
| `SaveGrid`: `CoplanarSources_...`, `NoSourceButSolid_...`, `Nothing_...`, `SourcesAtThree...`, `TooFew...` | 19 |
| `SaveGrid..., ObliqueSolid_NoMotionThroughIt`; `SaveGridAfterPressure, NoSolveForSet_...` | 20 |
| `SaveGridAfterPressure, FaceBeyondSolvedCells_ReachedBySolvedParticle_IsFilled` | 20 |
| `SolveLinearFit, ManySources_SameAsAllSources` (was `SaveGridBeforeForces, MoreThan64Sources_...`) | 13 |
| `SaveGridAfterPressure, FarSprayFaceWithNoSolid_Succeeds`; `GridToParticles, SolvedParticleReads...` | 23 |
| `GridToParticles`: `LinearField_...`, `ExactChange_...`, `SameSnapshots_...`, `FreeFall_...` | 22 |
| `GridToParticles`: `EachReason_...`, `ParticleInSolvedCell_...`, `SetMask_...` | 23 |
| `MixParticleVelocity`: `Example_...`, `Reason_...`, `TravelShareIndependentOfKept` | 9 |
| `SaveGrid..., GridOnlyRegionFace_IsASourceAndKeepsItsKind` (not in the first version) | cell-resize plan |
| `BuildTransferBuffers, IntoRunMemory_...`; `BuildGridSnapshot, RunMemoryOnePieceShort_...` | 6; 5 |
| `MaterialSets`: `TwoSetsApart_...`, `ParticleOfSetANeverAddsToSetB`, `BadMaskOrWrongSet_...` | 26 |
| `TransferError, EveryValue_HasNameAndMessage` | 3 |
| Python reference; comparison with the proof of concept | 14; 28 |
| GPU tests: `ParticlesToGrid`, snapshots, `GridToParticles`, cells, two sets | 18, 21, 24, 25, 26 |
| `GridValues, DefaultMade_IsEmptyAndMovable` (design 02 3, Ruling 14); the gate runs `reference/` (Ruling 13) | 4a; 13a |
