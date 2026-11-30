# Group B functional analysis (05 pressure, 06 viscosity, 07 materials, 08 solids, 09 gas, 15 sand)

S = C x (1+(K-1)/2) x (1+(F-1)/4) x (1+(P-1)/4). Built: nothing in this group is built (rebuild tree has base, contact, grid, particles only). Method paper: no section for any of these modules.

| Module | Score | Papers | Credit | Built | Plan tasks |
|---|---|---|---|---|---|
| 05 pressure | 247.75 | 16 | 74.33 | 0 % | 64 |
| 06 viscosity | 195.31 | 7 | 49.8 | 0 % | 40 |
| 07 materials | 46.75 | 6 | 11.22 | 0 % | 28 |
| 08 solids | 131.44 | 10 | 39.43 | 0 % | 45 |
| 09 gas | 123.13 | 9 | 35.09 | 0 % | 31 |
| 15 sand | 58.25 | 3 | 11.36 | 0 % | 34 |
| total | 802.63 | | 221.23 | 0 % | 242 |

## 05 pressure (score 247.75, credit 74.33)

The largest module of the group: liquid geometry, air pockets, equations with in-solve coupling of blocking materials, sealed gas and guided free solids, a mixed-size multigrid-preconditioned CG on GPU, and an out-of-core batched form shared with viscosity and gas. Design and plan (64 tasks) are written; nothing is built and the method paper has no pressure section yet.

Hardest: Batched out-of-core solve (SolveBatches) together with the mixed-size ladder, which must give the one-piece result for every cut. Design written: yes; plan written: yes; paper sections: none.

| Function | Class | C | K | F | P | S | Failure modes |
|---|---|---|---|---|---|---|---|
| Distance to liquid surface from particles (radius per size level, 27-block search, per-material fields) | Convert | 3 | 2 | 3 | 3 | 10.125 | air read inside coarse cells if radius rule wrong (A65); 27-block neighbourhood misses particles across size changes; corner values not filled at every lattice place across piece borders |
| Clip cells and face pieces: six tetrahedra, filled/air/open volumes, open area, solid volume rate, pressure distance, liquid share | Convert | 4 | 2 | 4 | 2 | 13.125 | big face not equal to sum of its pieces (leak); degenerate tetrahedra at zero distances; kCellSplitBySolid on thin solids; liquid_share floor hides bad surfaces |
| Cell eighths and liquid-covered centres for viscosity | Convert | 3 | 3 | 3 | 1 | 9.0 | eighths not summing to filled_volume; centroid of empty parts undefined |
| Curvature, surface-tension jump and capillary step limit | Convert | 2 | 1 | 3 | 1 | 3.0 | flat gradient gives kSurfaceDirectionUnclear; parasitic currents at size steps |
| Boundary between two immiscible liquids (per-material distance, low_share, jump) | Convert | 3 | 3 | 4 | 2 | 13.125 | sign flips give spurious jumps; curvature noise on thin layers; batch concatenation order |
| Air pockets: labelling, classes, open-to-sky, blob_id lineage, polytropic pressure and step limit | Structure | 4 | 3 | 4 | 3 | 21.0 | vent vs wall decided by block allocation; kAirPocketFateUnknown aborts tries; lineage ties and split/merge gas amount loss; labels differ across batches |
| Pressure law, mixture bulk stiffness, carried pressure, volume correction (64-bisection in sealed blobs) | Convert | 3 | 2 | 3 | 1 | 6.75 | kPressureLawOutOfRange; drift correction fighting the solve; carried pressure missing after resize |
| Equation build: connections, face density, air-end precedence, blobs and classes, incompatible volume, pressure offset | Structure | 4 | 2 | 4 | 3 | 15.75 | sealed blob mismatch from moving solids; asymmetric or non-positive operator; cell order leaking into the constant; wrong reference pressure precedence |
| Guided free-solid rank-m term and guided solid motion (J, J^T M J Cholesky) | Convert | 3 | 3 | 3 | 2 | 11.25 | dependent columns give zero pivot; pivot drift of hinge; dq mismatch with direct product |
| Coupling inside the solve: blocking-material faces and sealed gas blob Schur elimination | Convert | 4 | 4 | 4 | 2 | 21.875 | added-mass instability if lagged; elimination not proven (Lean gap); blob row check fails silently; precedence between gas paths |
| Mixed-size multigrid ladder: size-level merges, rung 1 by block, direct-solve room, Cholesky terminal blobs | Convert | 5 | 3 | 4 | 4 | 30.625 | merge crossing blobs; preconditioner not SPD with sealed blobs; direct-solve room exhausted (Jacobi fallback slows); memory of rungs on GPU |
| Conjugate-gradient solve with fixed-order sums, sealed mean removal, restarts, cancel, many-block GPU | Convert | 4 | 2 | 4 | 4 | 18.375 | non-convergence at max_iterations; nondeterminism from reductions; one-thread phases leftover; false acceptance from running residual |
| Correction and independent check (one stop rule, flow imbalance report) | Signal | 2 | 1 | 2 | 1 | 2.5 | check reading solver vectors instead of velocity; limit calibration on four scenes |
| Pieces exposed for the joint viscous solve (GivenTerms, blob forms, CoupledVelocities, coupled push) | Transfer | 3 | 3 | 4 | 1 | 10.5 | sign conventions differ between forms; kLeftOut vs kIncluded mixups; short buffers |
| Batched out-of-core solves: SolveBatches cut, load, gather/scatter, label join, sweeps, copy report | Transfer | 5 | 4 | 4 | 5 | 43.75 | cut-dependent bytes; border width too small; copy time dominates (60 iterations x sweeps); failure key differs from one piece; staging bound |
| Deterministic connected labels (propagation, pointer jumping, join across batches) | Structure | 3 | 2 | 3 | 3 | 10.125 | schedule-dependent labels; slow convergence of propagation on long blobs |
| Buffers, memory estimate, RunMemory exactness, WriteSnapshotRange | Store | 2 | 1 | 2 | 2 | 3.125 | estimate not equal to handed-out bytes; corner places on piece borders |
| Open-sea relaxation and second-order Stokes wave | Convert | 2 | 1 | 2 | 1 | 2.5 | dispersion solve wrong; reflection from zones |
| Failure reporting (PressureFailure, first failure by stage then index) | Signal | 1 | 1 | 2 | 1 | 1.25 | different failure in batched vs one piece |

## 06 viscosity (score 195.31, credit 49.8)

Variational viscosity on a mixed-size staggered grid solved jointly with pressure by an outer loop over a CG velocity solve, now carrying blocking-material faces, guided free solids and sealed gas as unknowns plus slip length and solid force reports. Design and plan (40 tasks) are written; nothing is built and the paper has no viscosity section.

Hardest: Coupled unknowns of the joint solve (material band faces, guided free solids, sealed gas blobs) whose derivation is still under independent review (reconcile item 23). Design written: yes; plan written: yes; paper sections: none.

| Function | Class | C | K | F | P | S | Failure modes |
|---|---|---|---|---|---|---|---|
| Cell viscosity from ingredient volumes, one-ring fill | Convert | 1 | 1 | 1 | 1 | 1.0 | cell with liquid but no particle takes zero |
| Stretch samples with open-volume divisor (invariant with pressure flow imbalance) | Convert | 2 | 2 | 2 | 1 | 3.75 | invariant broken by area mismatch |
| Edge shear samples: stick at solids, free-surface face substitution, connectivity check | Convert | 4 | 3 | 4 | 2 | 17.5 | kLiquidAtEdgeNotConnected; kNoFacePairForShear; wrong distance to solid halves shear |
| Fitted shear samples at size changes and inclined solids (four independent nearest positions) | Convert | 4 | 4 | 4 | 3 | 26.25 | kTooFewNearbyFaces; ill-conditioned fit; energy not positive at size steps; exclusions kept forever (tests fail) |
| Sample order by block, by-face grouping, sqrt(dt W) storage for symmetric operator | Structure | 3 | 2 | 3 | 3 | 10.125 | nondeterministic layout; scatter instead of gather |
| Inner velocity solve: diagonal-scaled CG, two gather passes, true-error recheck | Convert | 3 | 2 | 3 | 4 | 11.812 | kVelocitySolveDidNotConverge for syrup; stiff systems at 10 Pa s |
| Outer pressure loop with measured responses (32 kept, orthogonalised) | Convert | 4 | 3 | 4 | 3 | 21.0 | stagnation (kPressureSolveDidNotConverge); inexact inner solve corrupts responses; many inner solves per step (cost) |
| Coupled unknowns: material band faces (stick), guided free-solid blocks, sealed gas blob unknowns | Convert | 5 | 5 | 5 | 3 | 45.0 | derivation unreviewed (item 23); band boundary leaves material inconsistent; two-solid samples drop force; non-SPD block if J rank deficient |
| Slip length (Navier) at fixed and driven solids | Regulate | 2 | 2 | 2 | 1 | 3.75 | infinite slip must give exact zero |
| Force on every solid by momentum exchange (stored R coefficients, per-solid tree sums) | Signal | 3 | 3 | 3 | 2 | 11.25 | force of second solid on a sample lost; guide reaction mixed in |
| Batched joint solve (sweeps, by-face view rebuilt per load, hundreds to thousands of sweeps) | Transfer | 4 | 4 | 4 | 5 | 35.0 | impractical runtime for syrup; border width two layers wrong; cut-dependent bytes |
| Capability exclusions (moving, inclined solid, size change at surface) | Signal | 1 | 1 | 1 | 1 | 1.0 | exclusion never lifted |
| Viscosity advice (XPIC-derived smoothing ratio, four-cell decay, Reynolds) | Signal | 1 | 4 | 2 | 1 | 3.125 | project's own derivation may be off |
| Buffers and memory estimate (about 0.9 GB for syrup scene) | Store | 2 | 1 | 2 | 3 | 3.75 | memory exhaustion on GPU |
| Power lost to viscosity and samples snapshot | Signal | 1 | 1 | 1 | 1 | 1.0 | negative power indicates bug |

## 07 materials (score 46.75, credit 11.22)

Material table plus one per-particle route for liquid, gas, snow and springy solids (Jacobi stretch directions, snow return, neo-Hookean), the support rule for face forces, sound speed step limit and work identity. Mostly ported maths with low unknowns; design and plan (28 tasks) are written, nothing is built.

Hardest: Support rule and internal force on grid faces with an honest omitted-impulse budget (replaces the force floor). Design written: yes; plan written: yes; paper sections: none.

| Function | Class | C | K | F | P | S | Failure modes |
|---|---|---|---|---|---|---|---|
| Material table: checks, derived spans, gas rules, export names | Store | 2 | 1 | 2 | 1 | 2.5 | bad table accepted; export name collisions |
| Stretch directions by one-sided Jacobi rotations | Convert | 3 | 1 | 3 | 2 | 5.625 | near-flat deformation passes; non-convergence in 16 sweeps; GPU register pressure |
| Snow response (clamp, permanent volume, hardening) | Convert | 2 | 1 | 2 | 1 | 2.5 | volume not conserved by clamp |
| Springy solid neo-Hookean force | Convert | 1 | 1 | 2 | 1 | 1.25 | J <= 0 collapse |
| One route: start/end of step response, (I + dt L) F, volume_ratio invariant, state check | Structure | 2 | 1 | 3 | 2 | 3.75 | L on wrong side; collapsed deformation hidden |
| Internal force on faces with support rule and omitted-impulse budget (fixed-order sums) | Transfer | 3 | 3 | 4 | 2 | 13.125 | low-mass faces blow up; omitted impulse grows silently; range-cut dependence |
| Sound speed bound and step limit | Regulate | 2 | 2 | 4 | 1 | 5.25 | bound not an upper bound in oblique directions; kMaterialUnstable |
| Travel share rule, per-particle friction, cell squeeze values | Regulate | 2 | 1 | 2 | 1 | 2.5 | travel near surface misclassified |
| Work identity oracle and work rates | Signal | 2 | 2 | 3 | 1 | 4.5 | mismatch beside solids reported only |
| Hit handling for snow (drop fitted change) | Signal | 1 | 1 | 1 | 1 | 1.0 | fitted change kept after hit |
| Batch operations on CPU/GPU, buffers from RunMemory, lowest-id failure | Store | 2 | 1 | 2 | 3 | 3.75 | CPU between GPU stages; estimate mismatch |
| Extension points for sand | Structure | 1 | 1 | 1 | 1 | 1.0 | enum growth breaks counts |

## 08 solids (score 131.44, credit 39.43)

Solid motion kinds, free-solid dynamics with guides, solid coverage on the grid, the motion map and its transpose shared with pressure, blocking-material and viscous band faces, material-to-material face contact, cutting plates and exchange checks. Design and plan (45 tasks) are written, nothing is built; the piston receiving-volume defect is carried as known open physics.

Hardest: Blocking-material faces and the viscous material band: material inertia and stick put into the liquid solves, with write-back into each material set. Design written: yes; plan written: yes; paper sections: none.

| Function | Class | C | K | F | P | S | Failure modes |
|---|---|---|---|---|---|---|---|
| Solid settings and one contact::Solid array per try (time and try tags) | Store | 2 | 1 | 2 | 1 | 2.5 | stale array used (kWrongTime) |
| Driven paths: keys, no jump inside a step, travel and turn limits, wave paddle, leaving scene | Regulate | 2 | 1 | 2 | 1 | 2.5 | key inside step; travel too far |
| Free-solid dynamics: gyroscopic term, guides (rail, hinge), pose after step, commit and reject | Convert | 3 | 3 | 3 | 1 | 9.0 | hinge drift; guide projection inconsistent with solve |
| Solids at faces: velocity sample and plate side | Transfer | 2 | 1 | 2 | 2 | 3.125 | wrong side near plate |
| Solid coverage at corners: analytic solids and blocking-material particle distances (27-block search) | Convert | 3 | 2 | 4 | 3 | 11.812 | particle radius exceeds block reach; ties between owners; leaks through thin solids |
| Open-to-sky flood over block boxes (CPU flood, GPU occupancy) | Structure | 3 | 2 | 3 | 2 | 8.438 | vent misread as wall |
| Motion map and transpose (corner areas, push and turning push, work identity) | Transfer | 4 | 3 | 4 | 3 | 21.0 | piston receiving volume 7.6 % vs 1 %; map and snapshot disagree; one owner per corner |
| Apply pressure to solids: per-group sums, guided motion, driven work | Convert | 2 | 2 | 3 | 2 | 5.625 | kSolidMovesTooFar after pressure |
| Blocking-material faces for the liquid solve and write-back of solved velocities (A18) | Transfer | 3 | 4 | 4 | 2 | 16.406 | faces without mass stay one way; double counting of internal force; lighter-than-water instability if wrong |
| Viscous material band faces, free-solid inputs and write-back of viscous solve (A26, A27) | Transfer | 3 | 4 | 4 | 2 | 16.406 | band edge inconsistency; larger-mass set choice |
| Contact reactions summed per solid (fixed order, batched block partials) | Transfer | 2 | 1 | 3 | 2 | 3.75 | batch-cut dependence |
| CollideSolids: material faces at solids and two-set contact on shared faces | Convert | 3 | 3 | 4 | 2 | 13.125 | unclear normal; momentum not conserved per axis |
| DriveWaves stage | Transfer | 1 | 1 | 1 | 1 | 1.0 | double application of relaxation |
| Cutting: plate sides, minimum plate thickness, reconnection, cut work | Structure | 3 | 3 | 4 | 1 | 10.5 | particles across plate; cut stays open needs two sets |
| Exchange checks: push, turning push, driven work, no penetration | Signal | 2 | 1 | 2 | 1 | 2.5 | floors hide small errors |
| Liquid force on every solid report | Signal | 2 | 2 | 2 | 1 | 3.75 | missing viscous share |

## 09 gas (score 123.13, credit 35.09)

Low-Mach gas on the shared grid with three stored scalars, burn, lift, background pressure per blob and a second pressure solve, coupled to liquid both ways (sealed blobs solved in the liquid solve, other gas one step late). Design and plan (31 tasks) are written, nothing is built.

Hardest: Gas beside liquid: sealed blobs listed for the liquid solve, background pressure per blob with equalise, held and coupled cases. Design written: yes; plan written: yes; paper sections: none.

| Function | Class | C | K | F | P | S | Failure modes |
|---|---|---|---|---|---|---|---|
| Gas amounts per cell: store, try and commit, snapshots | Store | 2 | 1 | 2 | 2 | 3.125 | try leaking into commit |
| Gas geometry from the liquid snapshot (kGas cells, liquid-closed pieces as moving boundary, open edges) | Convert | 3 | 3 | 4 | 1 | 10.5 | liquid surface velocity not conserved into gas; unknown edges closed wrongly |
| Starting amounts under moving geometry (handover, new cells, mass bookkeeping) | Convert | 3 | 4 | 4 | 1 | 13.125 | mass lost to closed cells; order dependence of handover |
| Sources and wind sampling (eighth-centre coverage) | Convert | 1 | 1 | 1 | 1 | 1.0 | big cell half covered |
| Burn (exact exponential) | Convert | 1 | 1 | 1 | 1 | 1.0 | ignition threshold flicker |
| Gravity take-back, wind and lift | Convert | 2 | 2 | 3 | 1 | 4.5 | still air pushed by round-trip error |
| Background pressure per blob: equalise, rate, held at atmosphere, coupled blob | Convert | 4 | 4 | 4 | 2 | 21.875 | blobs joining or splitting; kBackgroundPressureOutOfRange; rates disagree with liquid solve |
| Added volume rate and sealed-blob check through pressure (equations built twice) | Transfer | 3 | 3 | 3 | 2 | 11.25 | blob list differs between the two builds |
| Gas pressure solve via SolvePressure | Convert | 2 | 2 | 3 | 2 | 5.625 | kPressureSolveFailed; cancel mapping |
| Flow of amounts (donor cell, volume-implied divisor) | Convert | 3 | 2 | 3 | 2 | 8.438 | kStepTooLongForGasFlow; uniform state not kept |
| Gas seen by liquid and sealed blob list for the liquid solve (ApplyGasStepStart) | Transfer | 3 | 4 | 5 | 2 | 18.75 | lagged open gas instability; air pocket and gas double meaning; precedence errors |
| Marker upkeep (add at eighths, remove, velocity) | Regulate | 2 | 2 | 2 | 2 | 4.688 | markers in liquid; too few samples per cell |
| Results: temperature range, mass balance, step limit | Signal | 2 | 1 | 2 | 1 | 2.5 | volume error double counted |
| Capability check and scene rules | Signal | 1 | 1 | 1 | 1 | 1.0 | two gas laws disagree |
| Batched gas path (CPU marker upkeep, batched solve) | Transfer | 3 | 3 | 3 | 4 | 15.75 | copy cost; CPU grid copy stale |

## 15 sand (score 58.25, credit 11.36)

Sand as one more material kind (Drucker-Prager return in Hencky strain, sound bound, deformation split at a hit with friction-response derivative) plus an eight-rung diagnosis of the heap's settling creep. Design and plan (34 tasks) are written, nothing is built; the creep diagnosis is genuine research.

Hardest: Eight-step diagnosis of the settling creep: no paper or prior run establishes the cause. Design written: yes; plan written: yes; paper sections: none.

| Function | Class | C | K | F | P | S | Failure modes |
|---|---|---|---|---|---|---|---|
| Sand kind wiring into the materials route | Structure | 1 | 1 | 1 | 1 | 1.0 | enum counts out of sync |
| Drucker-Prager return in Hencky strain | Convert | 2 | 1 | 3 | 1 | 3.0 | division at cone tip; case misclassified near cone |
| Sand sound speed bound | Regulate | 2 | 1 | 3 | 1 | 3.0 | kMaterialUnstable |
| Deformation split at a hit with friction-response derivative (any normal, moving solid) | Convert | 3 | 3 | 4 | 2 | 13.125 | second hit ignored; stick/slip threshold flips |
| Faces kParticlesOnly, support rule, travel share | Regulate | 1 | 1 | 2 | 1 | 1.25 | approach speed lost on faces |
| Eight-step settling creep diagnosis | Signal | 4 | 5 | 5 | 2 | 30.0 | creep cause not found; time-step and grid-shift sensitivity; owner decision needed |
| Sand reference scene, preset and additions to step, I/O, render, add-on | Structure | 2 | 2 | 2 | 3 | 5.625 | Blender preset mismatch |
| GPU instantiation of sand per-particle functions | Structure | 1 | 1 | 1 | 2 | 1.25 | CPU-GPU case mismatch at cone |
