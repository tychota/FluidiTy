# Group C functional analysis (modules 10 to 14)

Framework: S = C x (1+(K-1)/2) x (1+(F-1)/4) x (1+(P-1)/4). Credit = 0.15 x score x (1+min(papers,10)/10).
Built: none of these modules exists in the rebuild tree (only base, contact, grid, particles), so every built fraction is 0.
Method paper: no section covers modules 10 to 14 yet (it stops at particles). Designs and plans are written for all five.

| Module | Functions | Score | Papers | Paper sections | Credit | Built |
|---|---|---|---|---|---|---|
| 10 step | 20 | 211.78 | 7 | 0 | 54.0 | 0 |
| 11 cell resize and batches | 20 | 259.75 | 12 | 0 | 77.92 | 0 |
| 12 I/O and CLI | 18 | 133.69 | 7 | 0 | 34.09 | 0 |
| 13 surface, foam and spray (render output) | 18 | 194.88 | 15 | 0 | 58.46 | 0 |
| 14 Blender add-on | 18 | 169.25 | 11 | 0 | 50.77 | 0 |
| **Total** | 94 | 969.35 | | | 275.24 | 0 |

Module 11 first version only (deferred grid-only region excluded): 192.23.

## 10 step (score 211.78, credit 54.0, built 0)

The step module is mostly orchestration and bookkeeping (stage order, try and commit, rejects, duration, AdvanceTo), largely ported and well specified, so knownness is low. Most risk sits in the sizing and memory machinery (plan, one block, limit raises), the batched layout and the new-cell fill in ChooseActiveCells, which must stay byte-exact across cuts, processors and raises.

Hardest: The batched-run seam: placing every try array, loading pieces, the stage-17 CPU instance, mirrors and counted copies so bytes and estimates match across cuts and processors.

| Function | Class | C | K | F | P | S | Main failure mode |
|---|---|---|---|---|---|---|---|
| Batched-run seam (StepArray placement, loaded try, grid pieces, stage 17 on the CPU, mirrors, counted copies) | Transfer | 5 | 3 | 5 | 4 | 35.0 | Wrong bytes across batch cuts (partials summed per piece, carrier arrays missing) |
| ChooseActiveCells (block marking, fill from the top, size-step check across cubes, build on the run's processor, regroup) | Structure | 4 | 3 | 4 | 3 | 21.0 | New cells of neighbouring cubes break the one-size-step rule (measured, not proven) |
| Physics-stage glue for stages 3 to 15 (solids, forces, waves, surface, coupled equations, gas solve, snapshots) | Transfer | 4 | 3 | 4 | 2 | 17.5 | Coupling arrays sized or ordered differently from the equations |
| Run plan and memory estimate (counts, allowed bytes, fit, mode choice, planned copies) | Regulate | 4 | 2 | 4 | 3 | 15.75 | Estimate differs from what the build hands out, so OutOfMemory or waste |
| ApplyLimits: raise limits mid-run, byte-identical to a run started with large limits | Regulate | 4 | 2 | 4 | 3 | 15.75 | Old plus new block exceed allowed bytes during the raise |
| GPU forms of the step's own stages (1, 2, 6, 16, 19, 20) with CPU/GPU parity | Convert | 4 | 2 | 4 | 3 | 15.75 | CPU and GPU differ beyond tolerance, or two GPU runs differ |
| Stage sequencing and the try frame (StageTable, skip rules, set order, ranges) | Structure | 4 | 2 | 4 | 2 | 13.12 | Stage order broken (force before the stage-5 snapshot), so own_motion counts it twice |
| Try and commit with a byte-exact reject (swaps, RejectTry, fallible CommitTry, unusable marking) | Structure | 4 | 2 | 4 | 2 | 13.12 | A stage gets a writable pointer into committed values, so a reject leaves the state changed |
| BuildSimulation: one reserved block per processor, buffers built as pieces, first grid from start cells | Store | 3 | 2 | 3 | 3 | 10.12 | A builder piece does not fit the block (planner bug) |
| Resize hand-over (ResizeTry, BuildResizedGrid, CPU grid copy, CommitResize/RejectResize) | Transfer | 3 | 2 | 4 | 2 | 9.84 | CPU and GPU resized grids disagree in version or block count |
| AddNewParticles (counter-keyed sources, open-sea removal and refill, gas marker upkeep) | Convert | 3 | 2 | 3 | 2 | 8.44 | Source jitter depends on the step (wrong Philox key) |
| BuildStartCells (refine to the wanted width, then closure passes) | Structure | 3 | 3 | 2 | 1 | 7.5 | Depth bound misses the free surface, so cells come out too coarse |
| MoveParticles glue (mix, contact move, travel check, material response) | Convert | 3 | 1 | 3 | 2 | 5.62 | Lowest-id over-travel particle depends on the range cut |
| Snapshot and resume, byte-exact | Store | 3 | 1 | 4 | 1 | 5.25 | Some committed state left out, so the resumed run diverges |
| AdvanceTo loop and callbacks (retries, raises, exact landing, resize and on_step_done order) | Structure | 3 | 1 | 3 | 1 | 4.5 | Last step lands one ulp short of the target time |
| Capability check (CheckSceneCanRun: every finding, levels, suggested changes) | Signal | 3 | 1 | 2 | 1 | 3.75 | A check stops at the first error and misses findings |
| Reject reasons, module-error mapping and failure selection | Signal | 2 | 1 | 3 | 1 | 3.0 | Module error mapped to the wrong RejectKind (capacity treated as shorten) |
| CheckStep and the next CommittedStepLimits | Signal | 2 | 1 | 3 | 1 | 3.0 | Reductions not exact in every order, so limits change with the batch cut |
| Step duration choice (11 limits, even steps to the target) | Regulate | 2 | 1 | 2 | 1 | 2.5 | Stale or infinite committed limits make steps too long and rejects repeat |
| Cancellation and failed processor | Signal | 1 | 1 | 2 | 1 | 1.25 | Cancel inside a solve not honoured until it ends |

Further failure modes of the top functions:
- Copy counts disagree with BatchPlan, so the plan does not fit
- Stage-17 CPU instance reads stale partials
- GPU-built grid differs from the CPU builder or the batched CPU copy
- Values carried by CellId wrong for new cells
- Gas reads liquid values from the wrong time level
- Gravity product not formed once per axis, so gas cannot undo it exactly
- Headroom too small for sources or refinement, causing a series of limit raises
- Driver-stack floor per thread wrong on real hardware

## 11 cell resize and batches (score 259.75, credit 77.92, built 0)

First-version resize is mostly ported, well-known numerics around a byte-exact transaction; its real risks are uncalibrated hysteresis and every-pass particle size matching. Batches and the deferred grid-only region carry most of the score: silent, scene-dependent failures, a hard slab-limit feasibility bound, and a research-grade grid-only region with reported instability.

Hardest: The batched execution core (WriteBatch/ReadBatch plus ApplyStagesInBatches): cut-independent bytes with stacked borders and block-run copies across CPU/GPU, under a planner whose budget must equal the allocation.

| Function | Class | C | K | F | P | S | Main failure mode |
|---|---|---|---|---|---|---|---|
| Grid-only region inside a step (grid-only amounts, carried velocity, blend in overlap layers) (deferred) | Convert | 5 | 4 | 5 | 3 | 37.5 | Velocity blend at the band edge unstable (Ferstl 2016) |
| Region transfer and its ledger (cells to grid-only and back, border refill) (deferred) | Transfer | 4 | 4 | 5 | 3 | 30.0 | Liquid counted twice or lost when a cell changes holder |
| WriteBatch and ReadBatch: build the piece, rebind arrays, copy block runs and particle groups, write back | Transfer | 4 | 3 | 5 | 4 | 28.0 | Stale binding passes the version check, so a stage reads another piece |
| BuildBatchPlan: whole-grid or piecewise solves, loaded block and particle sizing, slab limit, budgets equal to the allocation | Regulate | 4 | 3 | 4 | 4 | 24.5 | Planned budget differs from the allocation, so a run plans fine then runs out of memory |
| ApplyStagesInBatches: two passes, solves whole or in pieces, cancel between batches | Structure | 4 | 3 | 4 | 4 | 24.5 | Batched stage order differs from one-piece order |
| ResizeCells transaction: try, check, commit or reject byte-exact, GPU grid copy paths, copy counting | Structure | 4 | 2 | 4 | 3 | 15.75 | A late failure leaves a partial change |
| Stacked border and the per-try cut by bisection | Structure | 3 | 3 | 4 | 3 | 15.75 | Border one layer too thin: values silently wrong |
| Per-cell size change and two-part pass with merge hysteresis, same bytes on CPU, GPU and any cut | Regulate | 3 | 3 | 4 | 2 | 13.12 | Flicker: cells split and merge repeatedly (thresholds are starting values) |
| Particle size follows the cell (AdjustParticleCount every pass, both-grid check) | Transfer | 3 | 3 | 4 | 2 | 13.12 | Too-large particles reach the surface band unsplit |
| ResizeMap: source kind and old index for every new cell and face place | Structure | 3 | 2 | 3 | 2 | 8.44 | Surviving face pieces mapped to the wrong old piece |
| Remap of cell values (limited-slope split, sum merge, means, labels, gas, air pockets) | Transfer | 3 | 2 | 3 | 2 | 8.44 | Gas amount not kept across split or merge |
| Face velocity remap with inner face flows on a spanning tree | Transfer | 3 | 2 | 3 | 2 | 8.44 | Spurious divergence after split seen by the next pressure solve |
| Resize plan: split cap, closure, refused splits on keep-size cells, merges checked against the size-step rule | Structure | 3 | 1 | 3 | 2 | 5.62 | Closure misses a corner touch two levels bigger |
| Stage and array placement (kStagePlaces, whole-grid parts of stages 3, 9, 19) | Structure | 2 | 2 | 3 | 2 | 5.62 | An array read by a later pass has no whole instance |
| Sums across batches in fixed order | Signal | 2 | 2 | 3 | 2 | 5.62 | A module sums per piece, so totals depend on the cut |
| Depth below the surface (repeated minimum through liquid cells, capped) | Convert | 2 | 2 | 2 | 2 | 4.69 | GPU fixed-point loop stops too early across block ranges |
| Velocity gradient size (3x3 Frobenius norm on mixed-size cells) | Convert | 2 | 2 | 2 | 1 | 3.75 | Wrong neighbour beside bigger or smaller cells biases off-diagonal terms |
| Cell resize buffers, memory estimate rows, refinement factors upload per key | Store | 2 | 1 | 2 | 2 | 3.12 | Estimate rows differ from what is handed out |
| Liquid totals and the conservation check | Signal | 2 | 1 | 2 | 1 | 2.5 | Gas markers counted as liquid mass |
| SplitCell and MergeCells on the sorted cell list, then grid rebuild | Structure | 1 | 1 | 2 | 1 | 1.25 | List order broken after an edit, so BuildGrid rejects it |

Further failure modes of the top functions:
- Energy loss on coarse semi-Lagrangian cells damps waves
- Grid-only cells drained or overfilled
- Momentum not carried by removed particles
- Refill oscillates at the border
- Border blocks written back over the owner's values
- Copy volume makes batched steps several times slower than planned
- Slab limit makes wide scenes infeasible (10 x 5 m pool needs about 152 GB)
- Uncalibrated headroom overflows under mismatched particles

## 12 I/O and CLI (score 133.69, credit 34.09, built 0)

I/O and CLI has little numerics beyond the refinement volume and start seeding; it is mostly ported, well-understood engineering (files, hashing, locking, protocol). The risk is in silent exactness failures (a missing saved-state value, a misclassified physical field) and in the cross-module run orchestration and budget.

Hardest: Run build and frame loop orchestration: continue equals uninterrupted byte for byte across every material, cell resize and both batched modes, which depends on every module's saved state being complete.

| Function | Class | C | K | F | P | S | Main failure mode |
|---|---|---|---|---|---|---|---|
| Run build and frame loop orchestration (resume, start-from, callbacks, limits_raised rebuild, mode forced or rechosen) | Structure | 4 | 2 | 5 | 3 | 18.0 | Continue differs from uninterrupted for some material or mode |
| Planned cost before a run (budget, mode and verdict, fit suggestions, exact budget lines) | Regulate | 4 | 2 | 3 | 3 | 13.5 | Plan underestimates memory, so a run said to fit fails |
| Refinement volume builder (box, ellipsoid, closed-mesh parity raster, camera factor, pyramid, keys) | Convert | 4 | 2 | 3 | 2 | 11.25 | Parity rule mishandles rows through vertices or edges (holes, streaks) |
| Saved state and stored frame inputs (complete committed state of every module) | Store | 3 | 2 | 5 | 2 | 11.25 | A value the next step reads is not stored, so a resumed run drifts frames later |
| Listing transaction, crash cleanup, retention, fault-injection table | Transfer | 4 | 1 | 4 | 2 | 8.75 | Crash between rename and list entry blocks the next writer |
| Start particle seeding on the adaptive start cells | Convert | 3 | 2 | 3 | 2 | 8.44 | Mass off at coarse boundary cells or near solids |
| Output declarations and rebuild from kept frame inputs | Structure | 3 | 2 | 3 | 2 | 8.44 | Declared channels differ from what was written |
| Defaults filled once and derived values into ReadyScene (physical vs presentation tables) | Convert | 4 | 1 | 4 | 1 | 7.0 | A step-changing field put in presentation, so the fingerprint misses it and resume continues a different run |
| Output queue and single worker | Transfer | 3 | 1 | 4 | 2 | 6.56 | Simulation thread hangs on a full queue after the worker fails |
| Strict scene file reading and all-findings check | Signal | 3 | 1 | 3 | 2 | 5.62 | FlatBuffers parser does not refuse unknown fields as assumed |
| Array file format (aligned raw arrays beyond 2 GB, streaming BLAKE3, Python decoder) | Store | 3 | 1 | 3 | 2 | 5.62 | Uninitialised padding makes equal runs differ in bytes |
| Measured cost and time projection | Signal | 3 | 1 | 3 | 2 | 5.62 | Rejected-try copies double-counted, giving false warnings |
| CLI commands, event protocol and stop requests (CLI11, events, heartbeat, stdin helper, signals) | Signal | 3 | 1 | 3 | 2 | 5.62 | Heartbeat stalls during a long solve |
| Append-only file list with chained check bytes and torn-end recovery | Store | 3 | 1 | 3 | 1 | 4.5 | Torn last entry accepted or cuts too much |
| Writer lock and read-only lock probe | Regulate | 2 | 1 | 3 | 2 | 3.75 | Windows lock hides the holder bytes |
| Read-only queries (report, check --cache, read-particle) | Signal | 3 | 1 | 2 | 1 | 3.75 | Reflection diff misses nested fields, so check --cache says same |
| Run and output fingerprints and the continuing rule | Regulate | 2 | 1 | 4 | 1 | 3.5 | A physical field left out of the hash, so a changed scene resumes silently |
| Failures, messages, stable names and exit codes | Signal | 2 | 1 | 2 | 1 | 2.5 | An enumerator added without a name or message |

Further failure modes of the top functions:
- limits_raised rebuild loses waiting records
- Saved state listed for an incomplete frame
- Line templates drift from the add-on's parser
- Camera term over-refines and blows the memory budget
- Snapshot packing order differs between digest and file

## 13 surface, foam and spray (render output) (score 194.88, credit 58.46, built 0)

Module 13 records liquid motion and foam sources on a sparse lattice inside the step (CPU and GPU, batch-invariant, under try/commit), then on a CPU worker builds a safe-by-construction surface mesh with per-blob reuse of the moved last mesh, foam particles, counted volumes, and writes them to open formats chosen by a witness-driven table. Most risk sits in the surface field and frame strategy (new couplings on mixed-size particles and solids) and in the OpenUSD/Blender interchange, whose feasibility depends on external libraries and Blender's readers.

Hardest: The per-blob frame strategy coupled with moving the last mesh: matching moved pieces to field blobs through merges and splits while keeping the mixed mesh safe and ids coherent has no direct paper recipe.

| Function | Class | C | K | F | P | S | Main failure mode |
|---|---|---|---|---|---|---|---|
| Frame strategy: blob labels, per-blob moved-or-built choice, whole-mesh fallback, ids and ages | Regulate | 4 | 4 | 4 | 2 | 21.88 | Mapping moved pieces to field blobs is ambiguous when blobs merge or split, so wrong pieces are kept |
| Surface field (split wide particles, ordered trilinear splat, Gaussian, open share at solids, cut at solids, ingredient shares) | Convert | 4 | 3 | 4 | 3 | 21.0 | An inner surface or gap appears where particle sizes change or where particles are very coarse (A65 split rule) |
| Moving the last mesh (advect, Newton pull-back, edge-length and topology tests) | Convert | 4 | 3 | 4 | 2 | 17.5 | Pull-back fails often in fast flows, so ids rarely survive (silent quality loss) |
| Motion sample on a sparse lattice near the surface (RecordStep, CPU) | Transfer | 4 | 2 | 4 | 3 | 15.75 | Face interpolation at mixed-size or solid-adjacent faces marks points not known, or known with the wrong value, so the surface and foam lose motion |
| Step recorder on the GPU (device passes, prefix sum, read-backs, copy counts) | Transfer | 4 | 2 | 4 | 3 | 15.75 | CPU and GPU disagree on the known flag near the weight floor, or the point list differs |
| Open-format writers (Alembic, USD, OpenVDB, solid-motion JSON) with the axis conversion and metadata | Transfer | 3 | 2 | 4 | 4 | 13.78 | Alembic Y-up conversion or triangle winding is wrong, so the mesh renders inverted or rotated |
| Third-party library integration (OpenUSD static with plugin resources, Alembic Ogawa, OpenVDB, oneTBB, Imath, zlib via Conan) | Structure | 3 | 2 | 3 | 4 | 11.81 | Static OpenUSD cannot register schemas, or its plugInfo resources go missing at run time |
| Foam source detection (Ihmsen measures with normals and curvature taken from the distance field) | Convert | 3 | 3 | 3 | 2 | 11.25 | Central-difference curvature is noisy on a coarse distance field, so crests are missed or over-fired |
| Try/commit recording, batch-invariant ordering and frame liquid totals | Structure | 3 | 2 | 4 | 2 | 9.84 | A rejected try leaks events or samples into the record (stale pending state) |
| Mesh from the field, safe by construction (six tetrahedra, no merging into corners) | Convert | 3 | 2 | 3 | 2 | 8.44 | Near-zero values (tie rule) produce flat or near-degenerate triangles that fail the checks |
| Foam particle life cycle (add with owed counts and jitter, drag and wind motion, solid contact, kind hysteresis, removal) | Convert | 3 | 2 | 3 | 2 | 8.44 | Particles tunnel through thin or fast-turning solids between pieces |
| Volume offset, droplets and volume accounting against liquid totals | Regulate | 3 | 2 | 3 | 1 | 6.75 | An offset pass makes the mesh unsafe or inverts thin parts; halving or dropping leaves blobs visibly short |
| Several materials in a group: material labels and the inner sheet for two liquids | Convert | 3 | 2 | 3 | 1 | 6.75 | The inner sheet's seam vertices do not coincide with the outer mesh, so it is open or crosses |
| Output field contract and witness-driven format table | Signal | 2 | 2 | 3 | 3 | 6.75 | chosen and ChooseFormat drift apart (guarded by static_assert) |
| Frame orchestration, render output snapshot and resume, settings check and memory estimate | Structure | 3 | 1 | 4 | 2 | 6.56 | A resume from a snapshot does not give identical frames (missing owed counts or last sample) |
| Mesh checks (open/overused edges, pinched vertices, orientation, flat triangles, crossing pairs, volume/Euler) | Signal | 3 | 1 | 3 | 2 | 5.62 | The crossing-pair sweep misses near-coplanar intersections or flags shared-edge neighbours |
| Counted volumes (foam and gas) with zero, unknown and absent kept apart | Convert | 2 | 2 | 3 | 1 | 4.5 | Weight redistribution to known points breaks the count sum beside solids |
| Lattice blocks, trilinear reading, liquid motion in time and moved point | Structure | 2 | 1 | 2 | 1 | 2.5 | Block key packing overflows past 2^20 offsets for far coordinates |

Further failure modes of the top functions:
- A kept moved piece crosses a built one, so the whole frame is rebuilt and temporal coherence is lost often
- Age transfer to new vertices flickers between frames (temporal popping in renders)
- The open-share division near thin or moving solids gives a wrong height or a spurious crossing
- Field parts or blocks exceed the limits on large scenes, so the surface is left out (kTooManyFieldParts)
- Piece-count and Euler agreement passes while the mesh has drifted from the field locally
- Moved vertices leave the recorded lattice reach (kMotionNotKnown) in splashes
- A border narrower than the 2-spacing neighbour reach at batch cuts gives different values per batch
- Sample read-back per committed step grows past the time budget at high samples_per_frame

## 14 Blender add-on (score 169.25, credit 50.77, built 0)

The Blender add-on computes no physics; its weight sits in the Blender-dependent parts (witness tests, the all-or-nothing link transaction, the keyed-motion scene reader) plus the non-blocking supervisor and packaging. The pure-logic layer is large but textbook, and its failures are mostly caught by unit tests.

Hardest: The witness tests: a headless Blender 5.3 harness measuring reader behaviour on writer output to choose a format, with no paper and knock-on removal of writers and link routes.

| Function | Class | C | K | F | P | S | Main failure mode |
|---|---|---|---|---|---|---|---|
| Witness tests deciding USD vs Alembic (headless Blender harness W1-W10, Cycles motion-blur measure, results to the format table) | Signal | 4 | 4 | 4 | 4 | 30.62 | Measurement artefacts record a false pass or fail and pick the wrong format |
| Link transaction in Blender (cache files, Mesh Sequence Cache, volume sequences, Transform Cache; all or nothing) | Transfer | 4 | 3 | 4 | 4 | 24.5 | Partial apply after an exception leaves dangling caches |
| Scene reader: Blender data to an immutable SceneDescription (matrices, half sizes, layered-action keys, slices under 8 ms) | Transfer | 4 | 2 | 4 | 4 | 18.38 | Orientation or half size wrong for sheared, mirrored or scaled matrices |
| Run supervisor worker thread (process groups, pause and cancel, never blocking, follow a run from an earlier session) | Structure | 4 | 2 | 4 | 3 | 15.75 | Worker thread or pipe blocks the solver or UI |
| Finding the native executable and packaging (per-platform bin, CUDA runtime, RUNPATH, extension build) | Structure | 3 | 2 | 3 | 4 | 11.81 | Executable bit lost in the zip or read-only extension folder |
| Wind from Blender force fields | Convert | 3 | 2 | 3 | 3 | 10.12 | Key times merged or interpolated wrong across fields |
| Refinement zones and camera term export (box, ellipsoid, closed mesh, PLY, camera FOV) | Convert | 3 | 2 | 3 | 3 | 10.12 | n-gon triangulation differs from bmesh, so open-edge counts are wrong |
| Blender UI layer (property groups, operators, panels, timer within 4 ms, idempotent register) | Structure | 3 | 1 | 3 | 3 | 6.75 | Holding a bpy object across a timer crashes after undo or file load |
| Cache comparison, staleness, run records and folders | Regulate | 3 | 1 | 3 | 2 | 5.62 | Edit marked stale wrongly, so Rebuild Outputs offered where a new run is needed |
| Starter node assets (point display, fire volume material, foam-on-surface mask) | Convert | 2 | 2 | 2 | 3 | 5.62 | Node identifiers change in Blender 5.3 |
| Quick check, findings merge and order, repair table | Signal | 3 | 1 | 2 | 2 | 4.69 | Duplicate or missing findings when quick and native lists merge |
| Scene file writer and scene digest | Transfer | 3 | 1 | 3 | 1 | 4.5 | A path the schema does not define fails the native check |
| Run state machine and the three facts | Regulate | 3 | 1 | 3 | 1 | 4.5 | Frame facts mixed up or moving backwards |
| Link plan building (declarations, fingerprint agreement, create/repoint/leave) | Convert | 3 | 1 | 3 | 1 | 4.5 | Mixed fingerprints accepted |
| Native facts mirrors and one-shot calls | Transfer | 2 | 1 | 3 | 2 | 3.75 | Event schema drift becomes NATIVE_CALL_FAILED |
| Journal reading (complete lines, 16 KiB limit, protocol and sequence checks) | Transfer | 2 | 1 | 3 | 1 | 3.0 | A line split at the byte limit dropped or parsed twice |
| Role, shape, motion and scene-field tables (one source for enums, labels, units) | Structure | 2 | 1 | 2 | 1 | 2.5 | A scene-file leaf has no table row, so a label or unit disagrees with the file |
| Substance presets and four reference scenes | Store | 2 | 1 | 2 | 1 | 2.5 | Preset numbers drift from I/O's presets |

Further failure modes of the top functions:
- Fixture preconditions false, so cases are NOT_RUN
- Blender reader behaviour differs from assumptions, cascading into removed writers and routes
- Blender 5.3 data API gaps force importer fallbacks
- Materials or modifiers on the artist's object lost on relink
- Parent, constraint or driver motion read as static
- Blender 5.3 layered-action API differs from what was probed
- Process orphaned, or killed on file load
- Windows vs POSIX process-group differences
