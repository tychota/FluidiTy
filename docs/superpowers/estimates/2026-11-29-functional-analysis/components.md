# Components and failure modes of the FluidiTy rebuild (second pass)

Component score = 4 x (1+(G-1)/2) x (1+(A-1)/2) x (1+(R-1)/4) x (1+(Perf-1)/4). Failure score = 3 x D x (1+(E-1)/2).
Built-equivalent counts `yes` in full and `partly` as half. Particles Tasks 1 to 13 count as built (Task 13 approved on its branch); Task 14 (checks, amounts) does not. All GPU code is compiled, never run, so every GPU-dependent `yes` still has hardware risk.

## Totals

| | Rows | yes / partly / no | Total | Built-equiv | Left | Built % |
|---|---|---|---|---|---|---|
| Components | 40 | 14 / 2 / 24 | 2154.19 | 679.76 | 1474.43 | 31.6 % |
| Failure modes | 50 | 8 / 18 / 24 | 1057.5 | 340.5 | 717.0 | 32.2 % |

## 1. Components (by score)

| # | Component | Kind | Built | G | A | R | Perf | Score | Used by; why |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Loaded batch pieces (WriteBatch/ReadBatch: block runs, particle groups, rebinding, write-back) | data | no | 5 | 4 | 5 | 5 | 120.0 | batches, step, particles, pressure, viscosity, gas, render; Border blocks never written back; copy volume may make batched steps several times slower. |
| 2 | Batched out-of-core solve sweeps and per-try cut by bisection (SolveBatches, sums across batches) | algo | no | 4 | 5 | 5 | 5 | 120.0 | batches, pressure, viscosity, gas; One-piece result for every cut; 60 iterations x sweeps of copies; border ~12x range. |
| 3 | Face-owned sums for particle-to-grid (per-face gather in fixed block order, same-side weights) | algo | no | 4 | 5 | 4 | 5 | 105.0 | transfer, materials internal force, solids; No atomics: each face gathers from groups; must be < 2x GridToParticles or the scheme changes; 4.7 kB stack. |
| 4 | Pressure ladder levels and multigrid sweeps on mixed sizes (size-level merges, rung by block, direct-solve room) | data | no | 5 | 4 | 4 | 5 | 105.0 | pressure, viscosity (outer), gas; Rungs in GPU memory; preconditioner SPD with sealed blobs; direct-solve room may run out. |
| 5 | Parallel grid build: key, stable sort, mark, prefix sum, scatter, byte-equal to the CPU builder | algo | yes | 4 | 5 | 4 | 4 | 91.88 | grid, step ChooseActiveCells, cell resize; Byte-for-byte equal to the CPU build, first failure equal across processors, no thread reads another's write. GPU half compiled, never run. |
| 6 | Compaction and placement for split/merge (AdjustParticleCount: cascades to smallest level, chunks of eight, prefix-sum places) | algo | no | 4 | 5 | 4 | 4 | 91.88 | particles, cell resize, step; 8^k descendants per thread, same ids on CPU, GPU and any range cut, waiting and lone particles. |
| 7 | Cell block ranges, border blocks (forward marking CPU/GPU) and stacked borders | data | yes | 4 | 4 | 5 | 4 | 87.5 | grid, cell resize and batches, transfer, pressure, viscosity; A border too thin makes piece readers silently answer none; 3.6 kB stack, 199 MB driver stack. GPU half compiled, never run. |
| 8 | Contact move kernel (swept first hit, slide, settle) under register and stack pressure | kernel | yes | 4 | 3 | 5 | 5 | 80.0 | contact, step MoveParticles; 255 registers, 12.8 kB stack per thread, 707 MB driver stack; divergent paths; compiled, never run. |
| 9 | Mesh contact traversal kernel (grown triangle as seven convex pieces, no-miss under rounding) | kernel | no | 3 | 4 | 5 | 5 | 80.0 | mesh solids, contact; No path may slip between pieces; divergent threads near meshes; exact rational oracle. |
| 10 | Viscous sample storage (by-block order, by-face grouping, sqrt(dt W)) and two-pass gathers | data | no | 4 | 4 | 4 | 4 | 76.56 | viscosity; Gather not scatter; layout must be deterministic; about 0.9 GB for the syrup scene. |
| 11 | CG solve with fixed-order dot products, sealed mean removal, restarts, many-block GPU | algo | no | 3 | 5 | 4 | 4 | 73.5 | pressure, viscosity inner, gas; No atomic reductions; one-thread phases; false acceptance from running residual. |
| 12 | cell_begin / group_begin grouping indexes (by block, cell place, id) | data | partly | 4 | 4 | 3 | 4 | 65.62 | particles, transfer, pressure (distance), contact, batches; CPU grouping built; GPU grouping (radix + prefix sum, lowest failing id) not built. |
| 13 | ResizeMap and remap tables (old index per new cell and face; inner face flows on a spanning tree) | data | no | 4 | 4 | 4 | 3 | 65.62 | cell resize, particles, gas, pressure; Built from a stale CPU copy in batched GPU runs; merged flows summed in one order. |
| 14 | Sparse mixed-size block grid and its tables (ids, blocks, neighbour tables, face pieces, corners, states, face kinds) | data | yes | 5 | 3 | 4 | 3 | 63.0 | grid, every grid reader: transfer, pressure, viscosity, solids, gas, cell resize, render; 240 face places per block, signed integer addressing, face piece stored once at size steps; 32-bit face index caps blocks at 17,895,697. GPU half compiled, never run. |
| 15 | Deterministic connected labels (propagation, pointer jumping, join across batches) | algo | no | 3 | 5 | 4 | 3 | 63.0 | pressure air pockets, gas blobs, render blobs, solids open-to-sky; Schedule-independent labels; long blobs converge slowly; join across batches. |
| 16 | Mesh box tree (Morton order, neighbours, angle-weighted pseudo-normals) and mesh buffers | data | no | 4 | 3 | 4 | 4 | 61.25 | mesh solids, contact, solids coverage, pressure clip; Built once on CPU; must fit GPU with 96 B extra stack per search. |
| 17 | Motion-sample lattice (sparse lattice blocks near the surface) and GPU step recorder | data | no | 4 | 3 | 4 | 4 | 61.25 | render; Border narrower than neighbour reach differs per batch; buffers compete with the solver. |
| 18 | Pressure equation storage (connections, blob rows, rank-m guided solid term, Schur elimination of sealed gas) | data | no | 4 | 3 | 5 | 3 | 60.0 | pressure, viscosity, gas, solids; Must stay SPD; elimination not proven; column dependence gives zero pivot. |
| 19 | Stable radix order, grouping by destination, exclusive prefix sum | algo | yes | 3 | 4 | 4 | 3 | 52.5 | base, grid, particles, pressure labels, render; Toolkit sort not documented stable, so own radix; uint32 prefix totals. GPU half compiled, never run. |
| 20 | Nearby-face weight tables across size changes (integer candidates, scaled weights, mean, spread, Cholesky; face form) | data | yes | 3 | 3 | 4 | 4 | 49.0 | grid, transfer, viscosity, render; Bound kMaxNearbyFaces proven 212 (was 76); 3.4 kB GPU stack per thread; ill-conditioned spread. |
| 21 | Surface field, safe mesh by six tetrahedra, mesh moving and per-blob frame strategy | algo | no | 3 | 3 | 4 | 4 | 49.0 | render; Edge-key sharing across blocks; O(n^2) crossing sweep; pull-back fails in fast flow. |
| 22 | Step try frame across modules (StepArray placement, byte-exact reject, fallible commit, unusable marking) | data | no | 4 | 2 | 5 | 3 | 45.0 | step, every module; Partial commit must mark the simulation unusable; grid storage taken back on reject. |
| 23 | Depth-below-surface fixed point and per-cell size decision (two-part pass, hysteresis) | algo | no | 3 | 4 | 4 | 2 | 43.75 | cell resize; Part 2 before part 1 on every range gives cut-dependent bytes; flicker. |
| 24 | Grid-to-particle gathers (velocity, fitted and exact change) and filled-face QR fits | algo | no | 3 | 3 | 4 | 3 | 42.0 | transfer; Rank loss copied silently from the nearest face; spread not invertible near walls. |
| 25 | Liquid distance field from particles (radius per level, 27-block search, corner values across pieces) | algo | no | 3 | 3 | 4 | 3 | 42.0 | pressure, solids coverage, render; 27-block reach misses particles across size changes. |
| 26 | Fixed-order tree sums without atomics (TreeSum, layered sums) | algo | yes | 2 | 5 | 3 | 3 | 40.5 | base, particles amounts, transfer, solids, pressure CG, render; Same bits whatever thread count, padding by count not buffer size. GPU half compiled, never run. |
| 27 | Grid pieces (translated neighbours, outside pieces), grid buffers, lent builder buffers, value binding | data | yes | 4 | 2 | 4 | 3 | 39.38 | grid, batches, every stage that reads a piece; Version check must stop a stale binding; builder buffers must not move while lent. |
| 28 | GPU math with bit-identical CPU/GPU results and the CheckCanRunOn self-check | algo | yes | 2 | 4 | 4 | 2 | 32.81 | base, every GPU half; No FMA contraction, own Rodrigues; compiled, never run. |
| 29 | Two-buffer particle try with per-block written marks, swap on commit | data | yes | 3 | 2 | 5 | 2 | 30.0 | particles, step, batches; Write pointer must never reach committed values; arrays written for some blocks only show the newest value per block. |
| 30 | Snapshots and saved state (exact grouping, every module's committed state) | data | no | 3 | 2 | 5 | 2 | 30.0 | particles, step, io, render; Any missing value makes a resumed run drift frames later. |
| 31 | Memory estimate rows and a run plan whose budget equals the allocation | data | partly | 3 | 1 | 4 | 5 | 28.0 | base, grid, particles, step, batches, io, render; Rows built for base, grid, particles; step RunPlan, BatchPlan and planned cost not built; driver-stack floor unknown on hardware. |
| 32 | Gas amounts per cell (try/commit), markers and blob background pressures | data | no | 3 | 2 | 4 | 2 | 26.25 | gas, pressure; Try leaking into commit; mass across moving geometry. |
| 33 | Buffers and RunMemory (one reserved block per processor, 256-byte pieces, slices, locked memory) | data | yes | 3 | 1 | 4 | 3 | 21.0 | base, every module; Pieces never freed alone; free GPU memory read after context creation. GPU half compiled, never run. |
| 34 | Cell and face clipping by six tetrahedra (filled/air/open volumes, open areas) | algo | no | 2 | 2 | 4 | 2 | 19.69 | pressure, viscosity, solids; Big face must equal the sum of its pieces or liquid leaks. |
| 35 | Grid value snapshots (before forces, after pressure) and per-set transfer arrays | data | no | 3 | 1 | 3 | 3 | 18.0 | transfer, pressure, viscosity, gas, render; Solved-only rule; values bound to a grid version. |
| 36 | Analytic solid array per try with left-out mask (64 bits) and reaction records | data | yes | 2 | 2 | 3 | 2 | 16.88 | contact, solids, step; Only first 64 solids can be left out; time and try tags guard staleness (solids side not built). |
| 37 | Third-party output libraries (OpenUSD static, Alembic, OpenVDB, oneTBB) | data | no | 2 | 1 | 3 | 4 | 15.75 | render, io, add-on; Static OpenUSD plugin resources; dependency conflicts; binary size. |
| 38 | Per-material particle arrays with stable ids, ingredients, limits, memory estimate | data | yes | 3 | 1 | 3 | 2 | 15.0 | particles, transfer, materials, contact, step, io; SoA arrays per material, saturating counts, ApplyParticleLimits copy on raise. |
| 39 | Particle removal compaction with reasons and amounts (Task 13) | algo | yes | 2 | 2 | 3 | 1 | 13.5 | particles, step (open sides, open sea); Approved on its branch; stable compaction keeps order. |
| 40 | Run folder, array file format, append-only file list, output queue | data | no | 2 | 1 | 4 | 2 | 13.12 | io, render, add-on; Torn last entry, uninitialised padding, rename semantics on Windows. |

## 2. Failure modes (by score)

| # | Failure mode | Handling | Built | D | E | Score |
|---|---|---|---|---|---|---|
| 1 | A block or batch cut that changes sums | prevented | partly | 5 | 5 | 45.0 |
| 2 | A mesh first hit slipping between the pieces of a grown triangle | prevented | no | 5 | 4 | 37.5 |
| 3 | Different bytes on CPU and GPU, or between two GPU runs | prevented | partly | 5 | 4 | 37.5 |
| 4 | A collision in a corner or wedge between several solids | accepted | yes | 5 | 3 | 30.0 |
| 5 | A capacity limit hit mid-run (raise limits byte-identically) | rejected | partly | 4 | 4 | 30.0 |
| 6 | A solve that does not converge (syrup, stiff viscosity, batched sweeps) | open | no | 5 | 3 | 30.0 |
| 7 | Added-mass instability of light solids and blocking materials | prevented | no | 5 | 3 | 30.0 |
| 8 | Sand settling creep | accepted | no | 5 | 3 | 30.0 |
| 9 | An unsafe render mesh or lost surface ids in fast flow | rejected | no | 4 | 4 | 30.0 |
| 10 | A plate seen from the wrong side / two sides at one face | prevented | partly | 4 | 3 | 24.0 |
| 11 | A solid thinner than the tolerance or a cell (leak through) | rejected | partly | 4 | 3 | 24.0 |
| 12 | Dense meshes and sharp grooves (16-hit rest, grooves under 32.8 deg) | accepted | no | 4 | 3 | 24.0 |
| 13 | A resize cascade or flicker (split/merge repeat) | open | no | 4 | 3 | 24.0 |
| 14 | A border one layer too thin (silently wrong values) | open | partly | 4 | 3 | 24.0 |
| 15 | GPU register, stack or driver-stack exhaustion | open | partly | 4 | 3 | 24.0 |
| 16 | Air pocket fate unknown, vent read as wall | rejected | no | 4 | 3 | 24.0 |
| 17 | Particles piling up beyond eight per cell, waiting or lone groups persisting | open | no | 4 | 3 | 24.0 |
| 18 | A material instability (sound speed, low-mass faces, J <= 0) | rejected | no | 4 | 3 | 24.0 |
| 19 | A plan that fits but runs out of memory (estimate not equal to allocation) | prevented | partly | 4 | 3 | 24.0 |
| 20 | A resumed run that differs | prevented | no | 4 | 3 | 24.0 |
| 21 | Batched copy cost that dominates (performance failure) | open | no | 4 | 3 | 24.0 |
| 22 | A particle fast enough to cross several cells in a step | rejected | partly | 3 | 4 | 22.5 |
| 23 | Coupled viscous unknowns derived wrongly | open | no | 5 | 2 | 22.5 |
| 24 | Mass loss in split/merge or resize | prevented | partly | 3 | 4 | 22.5 |
| 25 | Rounding near cell sides (containing cell, grouping, touching rule) | prevented | yes | 3 | 4 | 22.5 |
| 26 | Grid-only region at a band edge (not in the first version) | accepted | no | 5 | 2 | 22.5 |
| 27 | A particle squeezed between a moving and a fixed solid | rejected | yes | 4 | 2 | 18.0 |
| 28 | A turning solid close call (slow approach, flush turning boxes, carry off a face) | rejected | yes | 4 | 2 | 18.0 |
| 29 | A cell size that cannot be met (domain too large, size-step rule, slab limit) | rejected | partly | 3 | 3 | 18.0 |
| 30 | A solve accepted falsely or nondeterministic (running residual, reductions) | prevented | no | 3 | 3 | 18.0 |
| 31 | A liquid leak at a size step (big face not equal to sum of pieces) | prevented | partly | 3 | 3 | 18.0 |
| 32 | Sealed gas blobs joining or splitting, background pressure out of range | rejected | no | 4 | 2 | 18.0 |
| 33 | A merge that adds energy | prevented | yes | 3 | 3 | 18.0 |
| 34 | Memory exhaustion mid-run | rejected | partly | 3 | 3 | 18.0 |
| 35 | A partial commit or reject that leaves the state changed | prevented | partly | 4 | 2 | 18.0 |
| 36 | First failure differs between processors or cuts | prevented | partly | 3 | 3 | 18.0 |
| 37 | A library or Blender version change | accepted | no | 3 | 3 | 18.0 |
| 38 | Two liquids that do not mix blended or with spurious jumps | accepted | no | 4 | 2 | 18.0 |
| 39 | A particle leaving through an open side | prevented | partly | 2 | 4 | 15.0 |
| 40 | Friction between solids that move differently | accepted | yes | 3 | 2 | 13.5 |
| 41 | A display watchdog killing a long launch | open | no | 3 | 2 | 13.5 |
| 42 | NaN propagation | rejected | partly | 3 | 2 | 13.5 |
| 43 | A crash mid-write or torn file list | prevented | no | 3 | 2 | 13.5 |
| 44 | A wave paddle receiving volume | accepted | no | 3 | 2 | 13.5 |
| 45 | An orphaned process or blocked UI | prevented | no | 3 | 2 | 13.5 |
| 46 | Foam tunnelling or hitting its count cap | accepted | no | 2 | 3 | 12.0 |
| 47 | More blocks than the limit (17,895,697) | rejected | partly | 2 | 2 | 9.0 |
| 48 | Read and write arrays that alias | rejected | yes | 2 | 2 | 9.0 |
| 49 | Index or prefix overflow (uint32 totals, face places) | prevented | yes | 2 | 2 | 9.0 |
| 50 | A last step that lands short of the target time | prevented | no | 1 | 3 | 6.0 |

### How each is handled (modules)

- **A block or batch cut that changes sums** (base, grid, particles, transfer, pressure, viscosity, batches, render): Fixed-order tree sums, face-owned gathers, stacked borders, BatchedEqualsOnePiece tests; base and grid built, the consumers not.
- **A mesh first hit slipping between the pieces of a grown triangle** (mesh solids): Seven convex pieces with shared rounding rule, exact rational test reference.
- **Different bytes on CPU and GPU, or between two GPU runs** (base, contact, grid, particles, all GPU halves): Bit-identical math, self-check, lowest-id failure; every GPU half compiled, never run.
- **A collision in a corner or wedge between several solids** (contact, mesh solids): Wedge solver and rest gap; known limits: false kStartsInNarrowGap at cusps, kTooManyHits in necks, array order moves position by an ulp.
- **A capacity limit hit mid-run (raise limits byte-identically)** (step, particles, grid, batches, io): kRaiseLimits, ApplyLimits with old+new block under allowed bytes; no result depends on capacity. ApplyParticleLimits built; ApplyLimits not.
- **A solve that does not converge (syrup, stiff viscosity, batched sweeps)** (viscosity, pressure, gas, batches): kVelocitySolveDidNotConverge / kPressureSolveDidNotConverge reject; batched syrup needs hundreds to thousands of sweeps (impractical runtime).
- **Added-mass instability of light solids and blocking materials** (pressure, solids, viscosity, materials): In-solve coupling (A18, A26, A27) with write-back; elimination not proven in Lean.
- **Sand settling creep** (sand, materials): kSandSettlingCreep known limit; eight-step diagnosis, cause unknown.
- **An unsafe render mesh or lost surface ids in fast flow** (render): Checks reject, whole-mesh fallback; pull-back fails often in splashes (silent quality loss).
- **A plate seen from the wrong side / two sides at one face** (contact, transfer, pressure, solids): Plate side rule in contact built; capability kThinSolidInsideOneCell and kMoreThanOnePlateNearAFace (kMaxSidesAtFace=2) not built.
- **A solid thinner than the tolerance or a cell (leak through)** (contact, mesh solids, pressure, grid): kSolidTooThin built for analytic solids; mesh thin parts are a known limit (A94), measured not bounded; kCellSplitBySolid not built.
- **Dense meshes and sharp grooves (16-hit rest, grooves under 32.8 deg)** (mesh solids): Rest after 16 mesh hits loses travel silently; sharp grooves end in kEndsTooCloseToSolid.
- **A resize cascade or flicker (split/merge repeat)** (cell resize, particles): Merge hysteresis and wait counters; thresholds are starting values, not calibrated.
- **A border one layer too thin (silently wrong values)** (grid, batches, render): Grid border marking built; a too-small border list is not detected (readers answer none).
- **GPU register, stack or driver-stack exhaustion** (contact, grid, mesh solids, transfer, render): Contact 255 regs / 12.8 kB stack; grid 3.6 kB; mesh +96 B; transfer 4.7 kB; driver-stack floor unknown on hardware.
- **Air pocket fate unknown, vent read as wall** (pressure, solids, gas): kAirPocketFateUnknown aborts the try; open-to-sky flood over block boxes.
- **Particles piling up beyond eight per cell, waiting or lone groups persisting** (particles, cell resize): AdjustParticleCount chunks and waits; unbounded accumulation named as a risk.
- **A material instability (sound speed, low-mass faces, J <= 0)** (materials, sand): kMaterialUnstable / kStepTooLong; support rule with omitted-impulse budget replaces the force floor.
- **A plan that fits but runs out of memory (estimate not equal to allocation)** (step, batches, io, every module estimate): Estimate rows exact by construction (RunMemory exactness tests); planner not built.
- **A resumed run that differs** (io, step, particles, every module saved state, render): Fingerprints and the continuing rule; byte-exact snapshot of every committed value.
- **Batched copy cost that dominates (performance failure)** (batches, pressure, viscosity, gas): Copy time 60 iterations x sweeps; may force redesign after measurement.
- **A particle fast enough to cross several cells in a step** (step, particles, contact, materials): Travel limit (half a cell, per particle width) estimated from committed values, checked on the try, kShortenStep; contact refuses far out-of-domain paths. Step not built.
- **Coupled viscous unknowns derived wrongly** (viscosity, solids, gas): Derivation still under independent review (reconcile item 23).
- **Mass loss in split/merge or resize** (particles, cell resize, gas): Formulas keep mass exactly (built); ComputeAmounts and the conservation check (Task 14, resize) not built.
- **Rounding near cell sides (containing cell, grouping, touching rule)** (grid, particles, contact): Integer addressing and tie rules; contact touching rule and rim-edge fix.
- **Grid-only region at a band edge (not in the first version)** (cell resize, transfer): Excluded (A64); blend at the band edge unstable (Ferstl 2016), energy loss on coarse cells.
- **A particle squeezed between a moving and a fixed solid** (contact, solids): kSqueezedBetweenSolids under 0.8953 deg (one face) or 1.7906 deg (two); met at step start, no shorter step cures it, so the run stops.
- **A turning solid close call (slow approach, flush turning boxes, carry off a face)** (contact, mesh solids): kSlowApproachToTurningSolid after 128 advances; kTurningSolidNearOtherSolid at flush seams; third-order drift accepted.
- **A cell size that cannot be met (domain too large, size-step rule, slab limit)** (grid, step, cell resize, batches): kDomainTooLargeForSmallestCell / kDoesNotFit; shared cell size rule built; new-cell size-step facts measured, not proven; 10x5 m pool needs ~152 GB slab.
- **A solve accepted falsely or nondeterministic (running residual, reductions)** (pressure, viscosity): Independent check on velocity with one stop rule, true-error recheck, fixed-order dot products.
- **A liquid leak at a size step (big face not equal to sum of pieces)** (grid, pressure, transfer): Face pieces stored once (grid built); clip and equation build not built.
- **Sealed gas blobs joining or splitting, background pressure out of range** (gas, pressure): kBackgroundPressureOutOfRange; equalise on join; rates must agree with the liquid solve.
- **A merge that adds energy** (particles): Positive-gap merge; Lean proof built.
- **Memory exhaustion mid-run** (base, step, io): One reserved block per processor up front; kOutOfMemory at raise only. RunMemory built.
- **A partial commit or reject that leaves the state changed** (step, particles, grid, gas): Two buffers and swaps (particles built); fallible CommitTry marks unusable (step not built).
- **First failure differs between processors or cuts** (all modules, step): Lowest id / first by stage then index; built in contact, grid, particles.
- **A library or Blender version change** (io, render, add-on): Blender 5.3 only (A48), witness tests choose USD vs Alembic; static OpenUSD.
- **Two liquids that do not mix blended or with spurious jumps** (pressure, render): kLiquidsThatDoNotMixAreBlended until the sharp boundary exists; sign flips on thin layers.
- **A particle leaving through an open side** (step, particles, contact): Step removes particles beyond open sides before they travel far; RemoveParticles with reasons built (Task 13); contact kBadInput if not.
- **Friction between solids that move differently** (contact, solids): Mean over orders; can pass sticking in 5.5 % of responses.
- **A display watchdog killing a long launch** (grid, pressure, batches): Named in grid failure modes; no handling designed beyond splitting launches.
- **NaN propagation** (base, particles, step, all modules): Input checks in base/contact/grid; CheckParticles (Task 14) and CheckStep not built; tree sums can hide NaN by comparison.
- **A crash mid-write or torn file list** (io): Listing transaction, chained check bytes, torn-end recovery, fault-injection table.
- **A wave paddle receiving volume** (solids, step): kWavePaddleReceivingVolume known limit (7.6 % vs 1 %).
- **An orphaned process or blocked UI** (add-on, cli): Supervisor thread, process groups, closed stdin as stop_after_frame.
- **Foam tunnelling or hitting its count cap** (render): Counted, not failed.
- **More blocks than the limit (17,895,697)** (grid, step, io): Grid refuses above kMaxCellBlocksLimit; the run plan and scene check are not built.
- **Read and write arrays that alias** (particles, contact, grid): Checked before access; the one allowed exact overlap in MoveParticles (A128).
- **Index or prefix overflow (uint32 totals, face places)** (base, grid, particles): Limits chosen so totals fit; saturating memory counts.
- **A last step that lands short of the target time** (step): Even steps to the target, exact landing.

## Reading

- The built half is the base layer (memory, order, sums, GPU math), the grid and its borders, contact and the particle arrays: high G and A but mostly done.
- What is left concentrates on out-of-core batches (loaded pieces, batched solves), the pressure ladder and solves, face-owned particle-to-grid sums and mesh contact: the components with Perf 5, where measurement may force redesign.
- Failure modes are mostly handled by design (prevented or rejected); the open ones are non-convergence of stiff viscous solves, resize flicker, GPU stack limits, thin borders and batched copy cost. Every `partly` built row depends on hardware runs that have not happened.
