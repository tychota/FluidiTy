# Functional analysis, group A

Modules: foundation, 01 contact, 01b mesh solids, 02 grid, 03 particles, 04 transfer. S = C x (1+(K-1)/2) x (1+(F-1)/4) x (1+(P-1)/4).

| Module | Score | Papers | Paper sections | Eng. credit | Built fraction |
|---|---|---|---|---|---|
| 00 foundation | 58.06 | 2 | 8 | 10.45 | 1.0 |
| 01 contact | 164.62 | 3 | 6 | 32.1 | 1.0 |
| 01b mesh solids | 209.28 | 10 | 0 | 62.78 | 0.0 |
| 02 grid | 188.19 | 9 | 9 | 53.63 | 1.0 |
| 03 particles | 146.19 | 6 | 9 | 35.09 | 0.342 |
| 04 transfer | 132.09 | 5 | 0 | 29.72 | 0.0 |

Group total 898.4; built 460.9 (51.3%). Design and plan written for all six modules. GPU code everywhere is compiled, not run.

## 00 foundation

Shared base: math with stated CPU/GPU bit equality, buffers, one reserved memory block per run, fixed-order sums, stable ordering, memory counts and the build/gate toolchain. All built and CPU-tested; GPU halves compiled, never run.

Hardest: Stable order and grouping that is deterministic on the GPU (radix sort, prefix sum), with fixed-order tree sums.

| Function | Class | C | K | F | P | S | Built |
|---|---|---|---|---|---|---|---|
| Scalar, vector and matrix math with bit-identical CPU/GPU results (Rodrigues rotation) | Convert | 2 | 1 | 2 | 2 | 3.125 | yes |
| RunOn choice and CheckCanRunOn with a GPU math self-check | Signal | 2 | 2 | 3 | 3 | 6.75 | yes |
| Buffer: arrays on the chosen processor, slices, copies, locked memory | Store | 2 | 1 | 3 | 2 | 3.75 | yes |
| RunMemory: one reserved block handing out 256-byte pieces | Store | 2 | 2 | 3 | 2 | 5.625 | yes |
| Sums in one fixed tree order on CPU and GPU | Convert | 3 | 2 | 3 | 3 | 10.125 | yes |
| Stable ordering, grouping by destination and exclusive prefix sum (GPU radix sort) | Structure | 4 | 2 | 3 | 3 | 13.5 | yes |
| Memory count and estimate rows (saturating) | Regulate | 2 | 1 | 2 | 1 | 2.5 | yes |
| Processor description and free GPU memory after context creation | Signal | 1 | 1 | 2 | 2 | 1.562 | yes |
| Build and gate toolchain: CUDA container, rules check, clang-format/tidy, CI | Structure | 3 | 2 | 3 | 3 | 10.125 | yes |
| PerParticleVelocity type (for_next_step, for_this_step) | Store | 1 | 1 | 1 | 1 | 1.0 | yes |

Main failure modes:
- Sums in one fixed tree order on CPU and GPU: thread-count-dependent result; NaN hidden by comparisons in largest magnitude.
- Stable ordering, grouping by destination and exclusive prefix sum (GPU radix sort): unstable ties giving run-to-run differences; uint32 overflow of prefix totals; toolkit sort not documented stable.
- Build and gate toolchain: CUDA container, rules check, clang-format/tidy, CI: gate reporting CUDA step passed when Docker is down; Windows CUDA job not green.

## 01 contact

Moves one particle per step without entering analytic solids (flat, plate, box, sphere, cylinder, domain box): swept first hit, friction response, slide, rest gap. Built and heavily tested on the CPU; the GPU batch is compiled, not run, and the design lists many measured known limits.

Hardest: MoveParticle start/slide/settle with the wedge solver (SolveSmallestCorrection) near several solids, cusps and turning solids.

| Function | Class | C | K | F | P | S | Built |
|---|---|---|---|---|---|---|---|
| Solid shapes, pose, motion, shape-changing turn, CheckSolid | Structure | 2 | 1 | 2 | 1 | 2.5 | yes |
| Distance, normal and face to each shape (true distance for sphere/cylinder, tie rules) | Convert | 3 | 1 | 3 | 1 | 4.5 | yes |
| Contact tolerance from scene scale; thin-feature check | Regulate | 2 | 3 | 3 | 1 | 6.0 | yes |
| Friction response of one velocity (stick/slip, world frame) | Convert | 2 | 1 | 2 | 1 | 2.5 | yes |
| Closed-form first hit on non-turning solids (box intervals, sphere and cylinder roots) with touching rule | Convert | 4 | 3 | 4 | 1 | 14.0 | yes |
| First hit on turning solids by stepping search with second-order advance | Convert | 4 | 4 | 4 | 2 | 21.875 | yes |
| Start classification and move to rest gap of several near surfaces (wedge solver, cusps) | Regulate | 5 | 5 | 5 | 2 | 37.5 | yes |
| Slide after hits: joint response on up to four surfaces, carry in a turning solid's axes | Convert | 5 | 4 | 5 | 2 | 31.25 | yes |
| Settle and end check (d >= tol/2) | Signal | 3 | 3 | 4 | 1 | 10.5 | yes |
| Solid reaction record (velocity change per reacting solid) | Transfer | 2 | 2 | 3 | 1 | 4.5 | yes |
| MoveParticles batch on CPU and GPU: call checks, failure by lowest id, left-out solids, GPU stack | Transfer | 4 | 3 | 4 | 4 | 24.5 | yes |
| Errors, close-call reasons and stable names | Signal | 2 | 1 | 2 | 1 | 2.5 | yes |
| Plate side and nearest solid surface sample | Signal | 2 | 1 | 2 | 1 | 2.5 | yes |

Main failure modes:
- Closed-form first hit on non-turning solids (box intervals, sphere and cylinder roots) with touching rule: path through grown rim edge missed (found and fixed); rounding re-hits the solid just touched.
- First hit on turning solids by stepping search with second-order advance: close call kSlowApproachToTurningSolid on hovering paths; overstated curvature bound.
- Start classification and move to rest gap of several near surfaces (wedge solver, cusps): kStartsInNarrowGap false positive near cusp; squeeze between closing solids not cured by shorter step; array order changes position by an ulp.
- Slide after hits: joint response on up to four surfaces, carry in a turning solid's axes: kTooManyHits in necks of touching balls; kSecondReactingSolid in a crease at every step length; carry leaves particle off a turning face.
- Settle and end check (d >= tol/2): settle pushes into an untouched solid; particle drifts off last tol/8 of a box top.
- MoveParticles batch on CPU and GPU: call checks, failure by lowest id, left-out solids, GPU stack: 255 registers and 12.8 kB stack per thread, 707 MB driver stack; per-call CPU-GPU synchronisation; GPU path never run.

## 01b mesh solids

Closed triangle meshes as solids: tree of boxes, true distance with pseudo-normal inside test, interval first hit on grown triangles, resting sweep, concave-corner slide and turning meshes. Designed and planned only; nothing built, and several limits (16 hits, overlap share, fallback volume) are left to measurement.

Hardest: First hit on a mesh grown by a radius through seven convex pieces per triangle, with a guarantee that no path slips between pieces under rounding.

| Function | Class | C | K | F | P | S | Built |
|---|---|---|---|---|---|---|---|
| Mesh shape in Solid, errors and MeshProblem | Structure | 2 | 1 | 2 | 1 | 2.5 | no |
| Builder: Morton order, tree of boxes, neighbours, angle-weighted vertex normals | Structure | 3 | 2 | 2 | 2 | 7.031 | no |
| Mesh checks: closed, orientation, flat triangles, sharp edges, self-crossing | Signal | 4 | 2 | 3 | 3 | 13.5 | no |
| Thinnest wall measure by inward rays | Convert | 3 | 3 | 4 | 2 | 13.125 | no |
| Distance and inside test by tree search (Baerentzen-Aanaes pseudo-normals) | Convert | 3 | 2 | 4 | 3 | 11.812 | no |
| First hit on a non-turning mesh: seven convex pieces per grown triangle as intervals | Convert | 5 | 4 | 5 | 3 | 37.5 | no |
| Far/near start cases and resting sweep at tol/2 | Regulate | 3 | 5 | 4 | 1 | 15.75 | no |
| Repeated move-out to rest gap in concave corners | Regulate | 3 | 4 | 4 | 1 | 13.125 | no |
| Slide with several hits on one mesh, surface-list replacement, rest after 16 mesh hits | Regulate | 4 | 5 | 5 | 2 | 30.0 | no |
| Turning mesh: stepping search and swept carry in own axes | Convert | 4 | 4 | 5 | 3 | 30.0 | no |
| Mesh-aware distance, velocity sample, contact scale for other modules | Transfer | 2 | 2 | 3 | 3 | 6.75 | no |
| Mesh buffers, memory estimate and MoveParticles on CPU/GPU with meshes | Store | 3 | 2 | 3 | 4 | 11.812 | no |
| Exact rational test reference for no-miss guarantee | Signal | 3 | 3 | 2 | 2 | 9.375 | no |
| Thin-part finding against 2.5 smallest cells | Signal | 2 | 3 | 4 | 1 | 7.0 | no |

Main failure modes:
- Mesh checks: closed, orientation, flat triangles, sharp edges, self-crossing: touching parts reported either way within rounding; self-crossing test slow on 1M triangles.
- Thinnest wall measure by inward rays: thin spot between sample points missed (measure, not bound).
- Distance and inside test by tree search (Baerentzen-Aanaes pseudo-normals): normal sensitive near edges (1e-6 turn); inside test wrong on self-crossing mesh; grid-side stages pay tree searches.
- First hit on a non-turning mesh: seven convex pieces per grown triangle as intervals: leak between pieces at shared edges under rounding; hit reported 0.8% beyond grown triangle; cost of tree traversal per particle.
- Far/near start cases and resting sweep at tol/2: decisions taken by last bits at shared edges; re-hit loops on flat faces.
- Repeated move-out to rest gap in concave corners: grooves sharper than 32.8 degrees end in kEndsTooCloseToSolid.
- Slide with several hits on one mesh, surface-list replacement, rest after 16 mesh hits: dense meshes lose travel silently; wrong normal chosen by rounding at right-angled corners.
- Turning mesh: stepping search and swept carry in own axes: close calls near turning concave parts; carry crossing a part.
- Mesh buffers, memory estimate and MoveParticles on CPU/GPU with meshes: 96 B stack per search on top of contact's; divergent threads near meshes; never run on GPU.

## 02 grid

Sparse cell blocks with cells of mixed sizes, face pieces, corners, nearby-face weights with a measured spread, a byte-equal parallel GPU build, borders and grid pieces, and the shared cell size rule. Built and CPU-tested (912 tests); GPU functions compiled, never run.

Hardest: Border blocks of a range (forward marking on CPU and GPU, stacked borders) so that grid pieces answer every reader as the whole grid.

| Function | Class | C | K | F | P | S | Built |
|---|---|---|---|---|---|---|---|
| Ids, addressing, fixed block order | Structure | 2 | 1 | 2 | 1 | 2.5 | yes |
| CPU grid build: id checks, sort, siblings, size-step rule, blocks, neighbour tables, states, face kinds | Structure | 4 | 3 | 4 | 2 | 17.5 | yes |
| Parallel GPU build (key, stable sort, mark, prefix sum, scatter) equal byte for byte | Structure | 5 | 3 | 4 | 4 | 30.625 | yes |
| Readers: FindCellAt, touching cells, face pieces, corners, cells near face, face search | Structure | 3 | 2 | 3 | 2 | 8.438 | yes |
| Weight curve (quadratic B-spline) | Convert | 1 | 1 | 1 | 1 | 1.0 | yes |
| Nearby faces across size changes: candidates in integers, scaled weights, mean, spread, Cholesky | Convert | 4 | 3 | 4 | 3 | 21.0 | yes |
| Weight seen from one face (face form, list-rule membership) | Convert | 3 | 3 | 4 | 3 | 15.75 | yes |
| Ranges, border blocks forward form CPU/GPU, stacked borders | Structure | 4 | 4 | 5 | 4 | 35.0 | yes |
| Grid pieces on CPU and GPU (translated neighbours, outside pieces) | Transfer | 3 | 3 | 4 | 3 | 15.75 | yes |
| Grid buffers, lent builder buffers, value binding, ReadGrid | Store | 3 | 2 | 3 | 3 | 10.125 | yes |
| Memory estimate and driver stack entries | Regulate | 2 | 2 | 3 | 3 | 6.75 | yes |
| Shared cell size rule and refinement factor pyramid | Regulate | 3 | 4 | 3 | 1 | 11.25 | yes |
| New cell neighbour facts for filling empty space | Regulate | 3 | 4 | 3 | 1 | 11.25 | yes |
| Errors and failure records | Signal | 1 | 1 | 2 | 1 | 1.25 | yes |

Main failure modes:
- CPU grid build: id checks, sort, siblings, size-step rule, blocks, neighbour tables, states, face kinds: face piece stored twice or missing at plane 4; first failure differs between processors.
- Parallel GPU build (key, stable sort, mark, prefix sum, scatter) equal byte for byte: a kernel reading what another thread writes; prefix sum adding words of an earlier launch; never run on hardware.
- Nearby faces across size changes: candidates in integers, scaled weights, mean, spread, Cholesky: kMaxNearbyFaces bound wrong (was 76, now proven 212); ill-conditioned spread losing digits; 3.4 kB per thread of GPU stack.
- Weight seen from one face (face form, list-rule membership): mismatch with list form by a bit; per-face cost repeating touching-cell search.
- Ranges, border blocks forward form CPU/GPU, stacked borders: border too small: piece readers silently return none; 3.6 kB stack, 199 MB driver stack; display watchdog on long launches.
- Grid pieces on CPU and GPU (translated neighbours, outside pieces): two pieces with equal block count pass each other's version check; corner places not mapping to the whole grid.
- Grid buffers, lent builder buffers, value binding, ReadGrid: builder buffers moved while lent; stale values read after rebinding.
- Shared cell size rule and refinement factor pyramid: shear factor uncalibrated; thin zone inside big cell missed.
- New cell neighbour facts for filling empty space: new cells of neighbouring cubes break the size-step rule (measured, not proven).

## 03 particles

Per-material particle arrays with stable ids, a two-buffer try and commit, grouping by cell block and cell place, split/merge/refill, count keeping, snapshots and batch copies. Arrays, try/commit, add, CPU grouping and the formulas with a Lean merge proof are built; remove, checks/amounts (in progress), GPU grouping, count keeping, snapshots and batch copies are not.

Hardest: AdjustParticleCount: split cascades to the smallest level, chunks of eight with waiting counts, same bytes on CPU, GPU and any range cut.

| Function | Class | C | K | F | P | S | Built |
|---|---|---|---|---|---|---|---|
| Per-material arrays, limits, ApplyParticleLimits, memory estimate | Store | 3 | 1 | 3 | 2 | 5.625 | yes |
| Try and commit with two buffers per array and per-block written marks | Structure | 4 | 3 | 4 | 2 | 17.5 | yes |
| Grouping by cell block, cell place and id on the CPU | Structure | 3 | 2 | 3 | 2 | 8.438 | yes |
| Grouping on the GPU | Structure | 3 | 2 | 4 | 4 | 13.781 | no |
| AddParticles to the waiting list with ids and counted copies | Transfer | 2 | 1 | 2 | 2 | 3.125 | yes |
| RemoveParticles with reasons and amounts | Transfer | 1 | 1 | 2 | 1 | 1.25 | no |
| Split, merge and refill formulas (shared) | Convert | 3 | 2 | 3 | 1 | 6.75 | yes |
| Lean proof that a positive gap merge adds no energy | Signal | 3 | 3 | 1 | 2 | 7.5 | yes |
| AdjustParticleCount on the CPU: split cascades, chunks, waiting and lone particles | Regulate | 5 | 4 | 4 | 2 | 27.344 | no |
| AdjustParticleCount on the GPU with prefix-sum places | Regulate | 4 | 3 | 4 | 4 | 24.5 | no |
| CheckParticles and ComputeAmounts (block partials then tree sum) | Signal | 2 | 1 | 2 | 2 | 3.125 | no |
| Snapshots and restore of the exact grouping | Store | 3 | 2 | 3 | 1 | 6.75 | no |
| Write and read particle groups for a batched run | Transfer | 3 | 3 | 4 | 3 | 15.75 | no |
| Errors, fields and field lists | Signal | 1 | 1 | 1 | 1 | 1.0 | yes |
| Per-particle references for split choice, chunks and loaded sets | Signal | 2 | 2 | 2 | 1 | 3.75 | no |

Main failure modes:
- Try and commit with two buffers per array and per-block written marks: write pointer at a committed buffer; array written for some blocks only; read==write aliasing bug.
- Grouping on the GPU: lowest failing id race; million-particle repeat differs.
- AdjustParticleCount on the CPU: split cascades, chunks, waiting and lone particles: particles pile up beyond eight per cell; waiting groups persist; range cut changes chunks.
- AdjustParticleCount on the GPU with prefix-sum places: 8^k descendants written by one thread (load imbalance); ids differ from CPU.
- Write and read particle groups for a batched run: border blocks copied back; piece map read per load cost; partly written arrays.

## 04 transfer

Moves velocity between particles and grid per material set: same-side face sums in a fixed order, two snapshots with filled faces, fitted and exact velocity changes, and the mix of own motion. Designed and planned only; its method sections still need rewriting for the grid as built, and nothing is built.

Hardest: Filled faces across plates and solids (QR fits at radii 2/3/4, solid correction) and the after-pressure solved-only rule.

| Function | Class | C | K | F | P | S | Built |
|---|---|---|---|---|---|---|---|
| Material sets, keys, errors | Signal | 2 | 1 | 3 | 1 | 3.0 | no |
| Builders of per-set arrays and their memory estimate | Store | 2 | 1 | 2 | 2 | 3.125 | no |
| Same-side weights and per-particle NearbyFaceSums carried across ranges | Convert | 3 | 3 | 4 | 3 | 15.75 | no |
| ParticlesToGrid face-owned sums in fixed block order | Transfer | 4 | 3 | 4 | 4 | 24.5 | no |
| Internal force deposit for solid materials | Convert | 2 | 2 | 3 | 2 | 5.625 | no |
| Grid snapshots before forces and after pressure, solved-only rule | Store | 3 | 2 | 4 | 2 | 9.844 | no |
| Filled faces: QR fit at radii 2,3,4, nearest source, solid velocity, solid correction | Convert | 4 | 3 | 5 | 3 | 24.0 | no |
| GridToParticles: velocity, fitted change, exact change, grid-only reasons | Convert | 4 | 3 | 4 | 3 | 21.0 | no |
| MixParticleVelocity | Convert | 1 | 1 | 2 | 1 | 1.25 | no |
| ComputeCellsFromParticles (mixture density, sensed volume ratio) | Transfer | 2 | 1 | 2 | 2 | 3.125 | no |
| GPU halves: thread per face and per particle, failure minimum, stack entry | Transfer | 3 | 3 | 4 | 4 | 18.375 | no |
| Python least-squares reference | Signal | 2 | 1 | 2 | 1 | 2.5 | no |

Main failure modes:
- Same-side weights and per-particle NearbyFaceSums carried across ranges: sums computed outside the particle's range; plate side mask not decidable from the face.
- ParticlesToGrid face-owned sums in fixed block order: order differs between cuts; weights computed twice (cost); kTooManySidesAtFace.
- Filled faces: QR fit at radii 2,3,4, nearest source, solid velocity, solid correction: rank loss copied from nearest face silently; kFaceCannotBeFilled; motion through oblique solid.
- GridToParticles: velocity, fitted change, exact change, grid-only reasons: spread not invertible near walls; fitted change wrong with uncentred values.
- GPU halves: thread per face and per particle, failure minimum, stack entry: 4.7 kB stack per thread; ParticlesToGrid slower than 2x GridToParticles forces a scheme change.

## Notes

- Particles: Tasks 1 to 12 are committed; RemoveParticles (Task 13) has no code in the tree; Task 14 (checks and amounts) is staged, not committed, so counted as not built.
- Mesh solids and transfer: no code; the method paper has no section for either. Transfer's method sections predate the grid as built (design section 4 lists what the plan must apply).
- Paper sections counted from `fluidity-method.typ` headings: foundation 8 (conventions, notation, run-on, buffer, memory estimate, run memory, fixed-order sums, stable order), contact 6, grid 9, particles 9 (one staged).
- Papers: foundation (Rodrigues; radix sort), contact (Stomakhin 2013, Hu 2018, Batty 2007), mesh (Baerentzen-Aanaes 2005, Ericson 2005, Hart 1996, Wang 2021, Brochu 2012, Zhang 2006, Provot 1997, Mirtich 1996, Eberly 2002, Guendelman 2005), grid (Ding 2020, Jiang 2015, Hu 2018, Stomakhin 2014, Wang 2020, Fei 2021, Wang 2026, Harlow-Welch 1965, literature-cell-size.md), particles (Jiang 2015, Ding 2020, Ferstl 2016, Wang 2020, Stomakhin 2013, Hu 2018), transfer (Jiang 2015, Ding 2020, Hu 2018, Fei 2021, Stomakhin 2014).
