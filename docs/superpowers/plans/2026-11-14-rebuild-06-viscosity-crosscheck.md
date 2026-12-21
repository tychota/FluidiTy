# Viscosity (module 6): cross-check of the owner's answers, decoupling and solids

Date: 2026-12-21. Independent review. Read: the pre-flight, design 06, design 05 section 12, designs 07, 08, 09
and 10 where they name viscosity, and the code of `../FluidiTy-rebuild` (branch `rebuild`, head `69c080d9`).
Code paths are relative to `../FluidiTy-rebuild/src/fluidity/`. `D:n` is design 06, `08:n` design 08, and so on.
Numbers marked "my estimate" are derived here from standard bounds. Nothing was run.

## 1. Summary

| Question | Answer checked | Verdict |
|---|---|---|
| Q1 names | "rate points" (coordinator) | Agree, with a change: one stem in every name; `sample_weight` is an owner-decided glossary word, so that one rename needs the owner (O6) |
| Q2 solid terms | own records now (owner) | Agree, with a change: lean records, one source for each value, and the open review of the A26/A27 derivations first (section 4b, O3) |
| Q3 guided solids | six free motions now (coordinator) | Agree |
| Q4 batched layout | defer all (owner) | Agree, with a change: keep the order rules of decision 9; give the missing mode its own error (O7) |
| Q5 output type | write `pressure::SolvedArrays` (owner) | Agree, with a change: two stated reasons are wrong (no copy exists either way; transfer reads no pressure type); the real gain is the mark; one pressure comment task first |
| Q6 reference | fit only (coordinator) | Agree; fix the wording: the fit is exact through four positions, and the choice of the four is what the reference must pin |
| Q7 exclusions | own task each, known-open on a miss (owner) | Agree, with a change: the lifts decide what a user can run (spheres, turning solids); order them, define the flags, decide the near miss (O5) |
| Q8 grid version | add `kWrongGridVersion` (coordinator) | Agree, with a change: `ViscosityFailure` takes the shape of `PressureFailure`; the map is total, not one to one |

Decoupling, in ten lines:

1. The dependency is already one way: viscosity uses pressure; pressure and transfer include nothing of viscosity.
2. Keep the joint solve. A split step (viscosity solve, then pressure solve) is wrong within about
   `sqrt(nu dt)` of every surface and solid: 6 mm, a third of the syrup stream. It breaks tests of section 7.
3. A split step would be faster, not slower: the joint solve costs about its outer iteration count times more.
4. Separate inside viscosity instead: an operator part (rate points, both passes, the velocity solve, the push on
   solids) that sees no pressure equation, and a joint part that alone calls pressure's solve pieces.
5. This costs no pass, no copy and no byte. It is mostly a rule on includes and on two input records.
6. Do not move types to a neutral folder now: 145 pressure files change for a gain in names only.
7. Write `pressure::SolvedArrays`. The joint solve is a pressure solve with a viscous velocity answer.
8. New finding: the pre-flight's Task 1 (P43-m2) is in the wrong files and may guard a call nobody makes.
   Design 05 says the joint solve uses pressure's ladder; plan 06 says it does not (O4).
9. New finding: the direction of the outer loop is the performance lever, far more than any type question (O4).
10. Owner answers changed: none reversed. Q2, Q4, Q5 and Q7 get the changes listed above.

## 2. Cross-check per question

### Facts of the pre-flight checked against the code

| Claim | Result |
|---|---|
| F11: 19 pressure errors, `kInternalFault` and `kOutOfMemory` last | True. `pressure/pressure_error.h:29-55` |
| F14: `SolvedArrays` at `pressure_solve.h:87`; `SolvePressure` takes it by reference and sets the mark | True. `pressure/pressure_solve.h:87-109`, `:263-269`; `pressure_solve_cpu.cc:2473`, `:2495` |
| F14, Q5: "transfer and the step read these arrays" | Half wrong. `transfer/grid_snapshot.h:214-220` takes a plain `grid::FaceValues<double>&` and `was_solved`. Transfer includes no pressure header at all. No built code reads `SolvedArrays::step_try`; only the writer sets it |
| Q5 option B: "the step copies them" | Wrong. Design 10 passes the same step arrays (`fields.velocity_after_pressure`, `fields.pressure`, the step-owned spans) to either solve (10:1652-1657, 10:1678-1680). No copy under A or B |
| F15: 216 nearby faces, a list of 888 bytes | True. `grid/weight_curve.h:53`, `grid/nearby_face_weights.h:136` |
| F16: no solids, materials, gas or step folder; pressure declared its own records | True. `pressure/pressure_equation_types.h:93`, `:103`, `:123`, `:133` |
| F17: six numbers for each free solid, no guide | True. `pressure/coupled_solve_pieces.h:294-297`, `pressure/free_solid_guide_math.h:12`, `:32`; `FreeSolidInertia` is 80 bytes with no allowed motions (`pressure_equation_types.h:103`, `:148`) |
| F18: batched GPU passes return `kRunOnCallFailed`; batched CPU about 50 times slower | True. Design 05:2631-2635, 05:2644; `pressure/pressure_solve.h` (Batched layout paragraph) |
| F19: flow imbalance is inflow minus outflow | True. `pressure/flow_imbalance.h:190`, `pressure_equation_types.h` (`flow_imbalance_before_pressure`) |
| F21: the zero diagonal check belongs to `ComputeOwnWeight`, files `coupled_solve_pieces.*` | Wrong place. P43-m2 is about the coarse rungs of `BuildPressureLadder` when it is given a scale (pressure ledger `progress.md:361`; design 05:2654). It is CPU and GPU work in `pressure_ladder_*`. Design 06 section 5 never builds a ladder; plan 06:1143 says "pressure's ladder is not used"; design 05:1699-1700 says the joint solve does use it. See O4 |
| Q6: "least-squares fit through four or more positions" | Wrong wording. D:159: "picks the four nearest independent positions and fits the exact linear change" |
| D section 6: "roughly 0.9 GB" for the syrup scene | Stale. The table of section 6 with A60's 52 bytes for each rate point sums to 1.09 GB, 2,180 bytes a cell |
| "Not checked" in the pre-flight: pressure pieces on viscosity's arrays | Checked. The pieces take grid values bound to the equations' grid version on the same processor. `grid::BindGridValues` (`grid/grid_values.h:276-294`) binds kept arrays each step. No copy is needed. `ApplyPressureLadderToArrays` runs on GPU memory (`pressure/pressure_ladder.h:301`) |

### Q1. "Samples" become "rate points": agree, with a change

Reason: "sample" is on the forbidden list of the dispatch template; pressure's "curvature points" is the model.
Change 1: use one stem. The proposal mixes `DeformationRatePoint`, `BuildViscosityPoints` and
`ViscosityPointsSnapshot`. Use `RatePoint` everywhere: `RatePoint`, `RatePointKind`, `BuildRatePoints`,
`RatePointsSnapshot`, `ReadRatePoints`, `kMaxFacesPerRatePoint`. One word, one search.
Change 2: `sample_weight` is an owner-decided word of the glossary (`docs/glossary.md:62`). A coordinator ruling
should not replace it. Ask the owner (O6); if yes, the glossary entry changes in the same task.
Risk: low, a mechanical rename. Cost later: none. `contact::SolidVelocitySample` keeps its name.

### Q2. Solid terms as viscosity's own records: agree, with a change

Section 4b gives the full reasoning. Short form: it follows pressure's built precedent, it turns the designed
dependency the right way round (design 08 has viscosity reading `solids::` types, which cannot be built), and it
avoids interim code that A26 already replaced. Changes: lean records, no second copy of a value the equations
hold, and the independent review of the derivations (D:1265, item 23) before the coupled tasks.

### Q3. Six free motions now, guides to the solids group: agree

Reason: pressure as built has no guide (Ruling 9). `AllowedMotions` is a solids type (08:262) that does not
exist. A viscous solve that keeps a guide while the inviscid one does not would move the same solid differently
by the liquid's viscosity. Risk: the three A59 tests leave the module (D:913-915); the solids group must then
touch pressure, viscosity and solids together. Cost later: small, if the design keeps "six slots for each solid"
(D:645): the guided form reduces the 6 x 6 block by `J` and changes no layout. The step must reject a guided
free solid until then; viscosity's records cannot express one.

### Q4. Defer the whole batched layout: agree, with a change

Reason: the GPU form cannot work (Ruling 119). A CPU-only batched form serves no memory limit: a CPU batched run
computes on whole CPU arrays (design 05:2586). It would only mirror a GPU form whose shape is not settled (the
GPU pressure solve in batches needs another dot rule, `pressure_solve.h`, Batched layout). Design 06 itself calls
the viscous form "possible, not practical" (D:727).
Change 1: keep decision 9 (D:1133) in the one-piece form: points ordered by block, dots as block partials then
`math::TreeSum`. It costs nothing now and keeps the later batched form equal in bytes.
Change 2: `kBadInput` says "your value is wrong". The truth is "not built yet", as for the three exclusions (O7).
Cost of the deferral: a viscous scene must fit whole. Design 06 gives 190 kB a block when the solves are whole
(D:827): about 2.7 million cells on 8 GB and 8 million on 24 GB (my arithmetic).

### Q5. The solve writes `pressure::SolvedArrays`: agree, with a change

The answer is right; two of its reasons are not (table above). What it really buys:
- the validity mark: without it the viscous outputs are the only solve outputs with no mark (Rulings 2 and 18);
- one shape for later readers: gas reads `sealed_gas_pressure` from one type instead of two (09:431-432); the
  step holds one bundle.
Changes:
1. Pressure's comments on `SolvedArrays` name `SolvePressure` only and state its elimination formula for the
   material velocity (`pressure_solve.h:92-104`). In the viscous solve that velocity is a solved unknown (A26).
   One comment-only pressure task, placed first, says who writes the type and what each field means there.
2. Keep design 06's stronger rule: on any failure the outputs keep their bytes, and the mark is 0.
3. The extra record holds `material_face_velocity_after_solve` and the free solid motion as six doubles for each
   solid, V then Omega: the layout of `CoupledVelocities::free_solid_motion`. No new motion type. The mark of
   `SolvedArrays` covers the extra record too: both are written before the mark is set.
Should both solves write a neutral type owned by neither? No: section 4, option B.

### Q6. One exact reference in Python, for the fit only: agree

Reason: the fit is a 4 x 4 exact solve with a choice before it (the four nearest independent positions, ties by
lower face index, an independence limit of 1e-4). That choice is where a wrong program hides, and exact fractions
pin it cheaply. The weights are one-line closed forms; the analytic cases of section 7 pin them.
A dense reference of the whole joint system (as pressure's) is not needed: the solve already checks both of its
equations on the result (`CheckFlowImbalance`, and the true error of the velocity solve).
Change: write the task as "choice and fit", with a nearly dependent set and a tie, not as "least squares".
Risk left open: the free-surface rule in partly filled cells is pinned only to 5 % (D:854).

### Q7. Each lift its own task, known-open on a miss: agree, with a change

Reason: design decision 12 already says so (D:1147-1149). Option B could stop the whole rebuild on a force
target; option C hides the capability without trying.
What the pre-flight does not say: the three lifts decide what a user can run. `has_inclined_solid` is "some
solid's axes are not the world axes, or it turns" (08:302), so a free solid that may turn sets it; the definition
does not mention round shapes (A74), whose surface is inclined everywhere. The module's tests call the solve
directly, so the sphere and cylinder tests can pass (D:919-920; D:1254 "neither is known-open") while the step
rejects the same scene (10:353-354). If the inclined lift misses, A27 and A74 are built and tested but closed
to users.
Changes: (1) run the inclined lift first, then the driven solid, then the size change; (2) design 06 states how
the flags treat free solids and round shapes; (3) decide the near miss (O5): only one of the three lifts has a
stated target (5 %, D:748), and the round cylinder test accepts 10 % (D:919).

### Q8. Add `kWrongGridVersion`: agree, with a change

Reason: pressure and transfer both have it; the older "no `kWrongGridVersion`" decision (D:84) predates the code.
One name for one fault across modules matters because `ToName` is the stable code the CLI reads.
Change 1: "one to one" is loose. The map is total: eight names are shared; the rest need a reason each. Derive
the table from the Fails lists of the pieces actually called. A value a legal scene can reach must not map to
`kInternalFault` (rule 8a).
Change 2: `PressureFailure` holds `cell_index` (a cell place), `face_piece_index`, `magnitude` and `limit`
(`pressure_error.h:59-67`). Design 06's `ViscosityFailure` holds a `CellId` and no `limit` (D:108-113). Give
`ViscosityFailure` pressure's five fields and 32-byte layout. Then "the indexes carry over" (F13) is true, and
the GPU status record can be the same.
Order: pressure's first four values, then viscosity's own, the exclusions, `kInternalFault`, `kOutOfMemory`.

## 3. Coupling map

Who includes whom today (counted in the code): pressure includes base, grid, contact and particles. Transfer
includes no pressure header. Nothing includes viscosity. The graph has no cycle.

What design 06 takes from pressure, and which part of viscosity needs it:

| Thing | Where in pressure | Use in viscosity | Part |
|---|---|---|---|
| `GeometrySnapshot`, `CellGeometry`, `FacePieceGeometry`, `CellEighthGeometry`, `FacePieceCentre`, the mark | `geometry_snapshot.h:30-45`, `geometry_types.h`, `viscosity_geometry.h` | volumes, areas, `solid_volume_rate`, centres for every rate point | operator |
| `ComputeFaceInertia` | `flow_imbalance.h:110` | face mass of the velocity solve; 0 marks a given face | joint (result is a plain array) |
| `PressureEquations` and its marks, counts, `free_solid_pushes`, `free_solid_motion_before_pressure` | `pressure_equations.h:177-203` | every piece below; the stale-input checks | joint |
| `PressureBuffers&` (written) | `pressure_buffers.h` | scratch of the check, the zero mean, the offset | joint |
| `ComputePressurePush`, `ComputeVolumeError`, `ComputeOwnWeight`, `ComputeStartPressure` (three forms each) | `coupled_solve_pieces.h:91-382` | steps 6 to 11 of D section 5 | joint |
| `CoupledVelocities`, `ComputeCoupledPush`, `ComputeBlockingMaterialVelocities` | `coupled_solve_pieces.h:268`, `:294`, `:355` | pressure half of the material faces and free solids | joint |
| `CheckFlowImbalance`, `SolveSettings`, `FlowImbalanceReport` | `coupled_solve_pieces.h:397`, `pressure_solve.h:55`, `:68` | the one acceptance rule | joint |
| `ApplyZeroMeanToSealedBlobs`, `ApplyPressureOffset`, `ComputeWasSolved` | `coupled_solve_pieces.h:420-470` | sealed blobs; what was solved | joint |
| `BuildPressureLadder` with a scale, `ApplyPressureLadderToArrays` | `pressure_ladder.h:222`, `:301` | built for the joint solve, unused by design 06 (O4) | joint, if used |
| `SolvedArrays` (written, Q5) | `pressure_solve.h:87` | outputs and mark | joint |
| `PressureFailure`, 19 errors | `pressure_error.h` | mapped | joint |
| `BlockingMaterialFace`, `SealedGasBlob`, `FreeSolidPush` | `pressure_equation_types.h` | counts and order of the coupled unknowns | joint |
| `SolveBatches` and its copies | `solve_batches.h` | deferred with Q4 | none now |
| `ComputeFlowImbalance` | `flow_imbalance.h:190` | the sign test of the stretch points (F19) | tests |

Read the column "Part". Only the geometry is needed to build rate points and to apply the viscous operator. The
velocity solve `(face inertia + dt x drag) velocity = momentum` takes its face inertia and momentum as plain
arrays. Everything else belongs to the outer loop, and pressure wrote `coupled_solve_pieces.h` for that loop
(its header: "Used by: the joint solve of velocity and pressure"). The coupling is wide, but it has one direction
and one place.

Readers of the outputs: transfer reads a plain face array and `was_solved`. Solids (08:533, 08:595, 08:626) and
gas (09:431) are designed to read plain arrays and spans. Only the step would hold `SolvedArrays` as a type.
Stage order: the joint part checks the marks of the geometry, the equations (`step_try`, `build_number`) and
`CellsFromParticles`; the operator part checks the geometry and the cell amounts only.

## 4. Decoupling options with costs

### 4.1 Joint solve or split step: the physics

Split step means: viscosity solves its own system, then pressure projects, each module with its own solve.

- Where the two agree: away from boundaries the viscous operator and the pressure projection commute, so a split
  is exact in the bulk.
- Where they differ: within about `sqrt(nu dt)` of a liquid surface or a solid. Syrup (10 Pa s, 1400 kg/m3) with
  a 5 ms step gives 6 mm: five cells of 1.25 mm, a third of the 2 cm stream (my estimate). Thin viscous sheets and
  threads are all boundary. The proof of concept moved from a split to the joint solve (D:57-59); design 06 gives
  this as the reason (D:17-18), and owner answers A5 and A6 follow it.
- The surface condition is "drag plus pressure equals the outside pressure". A split sets "drag is 0", then
  "pressure is the outside pressure". The test "free surface, stretched layer" expects
  `pressure = outside - 2 viscosity a` (D:854); a split gives `outside`.
- Rest: with sticking side walls, gravity then viscosity then pressure leaves a flow of order `g dt` beside the
  walls. "Syrup at rest" (D:855) holds only in the order pressure, viscosity, pressure: two pressure solves.
- Sealed gas: the test factors of D:885-886 are those of one implicit step; a split gives a product form. At
  the small step it differs by 5e-6 only; at the large step of D:886 by about 1.7 %, above the 1e-4 tolerance
  (my estimate).
- Stability: both forms are stable for any step. The loss is accuracy. Solids and gas: a split is simpler
  (pressure already carries them), but the liquid then sticks in one half step and slides in the other.

### 4.2 Joint solve or split step: the cost

Per step the joint solve costs `outer count x (one velocity solve + about 8 passes)`. A split costs one velocity
solve and one or two pressure solves. So the joint solve is slower by about its outer count.

- Inner iterations (my estimate, standard conjugate gradient bound with diagonal scaling, tolerance 1e-10):
  about `12 x sqrt(1 + 24 N)`, `N = nu dt / h^2`. Syrup at 5 mm and 5 ms: 70. At 2.5 mm: 140. At 1.25 mm and
  5 ms: 280, above the limit of 256 (D:246); at 1 ms: 125. Real counts are often below the bound. Measure early.
- One use of the operator at the syrup sizing reads both coefficient lists: about 0.5 GB of memory traffic.
- Memory: 2,180 bytes a cell (table of D section 6). The kept directions and responses of the outer loop are 512
  of them (23 %). A split would not need those.
- CPU to GPU traffic is the same in both forms: one small record for each outer iteration. No full-grid copy.

So a split step would raise speed and lower accuracy. The line: only the joint solve meets design 06's surface
tests. Keep it as the method.

### 4.3 The outer loop's direction: the real performance lever

Design 06 step 11 takes `direction = imbalance / pressure diagonal` (D:587; plan 06:1143 "pressure's ladder is not
used"). Design 05:1699-1700 says the joint solve uses the ladder built with `connection_scale`. The two designs
disagree, and pressure built the scaled ladder for this (`pressure_ladder.h:222`).

My estimate, for a uniform bulk (to be checked on a small scene before any design text changes):
- Diagonal only: good when the liquid is thick and few cells across (syrup stream, 16 cells: about 10 outer
  iterations). Poor when viscosity is low or the liquid is deep: the loop is then a pressure solve with no
  ladder, and the count grows with the cells across the liquid. Syrup at 5 mm in a pool 64 cells deep: about 70.
  Water given a small viscosity (A25 sends any viscosity above 0 to stage 11) can pass the limit of 256.
- Scaled ladder (design 05): good at low viscosity. Its count grows with viscosity (condition about `1 + 24 N`),
  so for thick liquid in a thin stream it is worse than the diagonal.
- Ladder pass on the unscaled equations plus `(2 x viscosity / filled volume) x imbalance`: the inverse of the
  outer operator in a uniform bulk at any viscosity. This is the standard form for unsteady Stokes flow. It needs
  no pressure change: `BuildPressureLadder(equations, nullptr, buffers)` and `ApplyPressureLadderToArrays`.

The outer loop measures each response (D:592), so the direction changes the count, never the accepted answer
beyond its tolerances. Consequence for the plan: P43-m2 (pre-flight Task 1) is needed only for the scaled ladder.

### 4.4 Options for the code boundary

| Option | What changes | Speed and memory | Cost |
|---|---|---|---|
| **A. Two parts inside `viscosity/`** (recommended) | Operator part: types, rate points, passes, velocity solve, push on solids, power lost. It includes from pressure only `geometry_snapshot.h`, `geometry_types.h`, `viscosity_geometry.h`. Joint part: `solve_viscosity_and_pressure.*` and the failure map, the only files that include pressure's equations, buffers, pieces and `pressure_solve.h` | None: same passes, same arrays | Two input records in place of one; one include rule (a line in `tools/check_rules.py` or a test); about the header split F24 already asks for |
| B. A plus a neutral folder for shared types | Move `SolvedArrays`, `SolveSettings`, `FlowImbalanceReport` (50 files), the coupling records (64 files), perhaps the geometry records (88 files) out of `pressure/`; 145 files in all | None | One or more mechanical tasks in a finished module of 320 files, with its full gate; a new public folder name. Removes no dependency: viscosity still calls pressure's pieces |
| C. Split step | Viscosity never sees an equation; the step calls pressure, viscosity, pressure | Faster by about the outer count; 512 bytes a cell less | Reverses A5 and A6; several tests of section 7 fail or change; wrong near surfaces |
| D. As designed | One `ViscosityInputs` with the equations, read by the build too | None | Unit tests of the operator need built equations; any pressure change can reach every viscosity file |

Other forms considered and set aside:
- Pressure owns the outer loop and takes a "velocity answer" hook (decision 1 option B, D:1070). The owner chose
  against it (A5, A6). It would reopen pressure and add a second solver there.
- Viscosity re-implements the flow imbalance and the check. Two definitions of one balance would break the
  invariant "stretch points equal the flow imbalance" and the rule "one limit for both solves".

Why A is enough: the only tie that physics forces is the outer loop. Option A puts that tie in one file pair and
lets the rest be tested with hand-built geometry and arrays. It keeps a split step possible later as a plain
sequence of calls, with no new numerics (O2). The deferred batched layout is not affected by any option.

One point to settle for A: step 2 says "one stretch point for each cell in the equations" (D:526). The operator
part has no equations. Define the set from the geometry (cells with `filled_volume > 0`), and let the joint part
test that each such cell has an equation.

## 4b. Solids: options and what the later modules expect

### How pressure handled solids, as built

Pressure declared its own plain records and let solids convert into them later: `FreeSolidPush` (56 bytes),
`FreeSolidInertia` (mass and inertia only, 80), `BlockingMaterialFace` (40), `SealedGasBlob` (56), in one header
shared with the GPU (`pressure_equation_types.h`). Motions are six doubles for each solid. Guides were deferred
(Ruling 9). Tests build the records by hand (`pressure/testing/coupled_scenes.h`, `coupling_scene_steps.h`).
Pressure also built, for viscosity, the forms that take material faces and free solids as given velocities
(`coupled_solve_pieces.h:276-405`). They have no caller yet.

### What designs 07, 08 and 10 expect

- Design 08 owns the viscous records: `ViscousMaterialFace` (08:606), `FreeSolidForViscousSolve` with
  `AllowedMotions` (08:507-516), `FreeSolidMotion` (08:519), `ViscousPushOnSolid` (08:522). It says "the viscosity
  design uses the solids types; solids does not include viscosity" (08:934). That cannot be built: viscosity
  comes first.
- The functions that take the results back read spans: `ApplyViscousSolveToMaterials` (08:626),
  `ApplySolvedMotionToSolids` (08:533), `ApplyViscousImpulses` (08:540).
- Design 08 also expects `pressure::FreeSolidInertia` to hold `allowed_motions` and pressure to include
  `solids/guide_math.h` (08:475, 08:916). Pressure as built has neither. The solids group owes that work.
- Design 07 gives `ingredient_viscosity()` as a span of doubles (07:156). It matches as it is.
- Design 10 calls stage 11 with the separate outputs and four spans (10:1652-1657) and lists the step-owned spans
  (10:1099-1105). Text only; nothing is built.

### The options

| Option | For | Against |
|---|---|---|
| **A. Own records now** (owner's answer; recommended) | Pressure's precedent. The right direction: solids includes viscosity's record header. The solve is built once with its full set of unknowns `(u, w, xi)`. Pressure's given-velocity forms get their first caller | Built on derivations that were never reviewed independently (D:1265). Some scenes of section 7 need stages that do not exist (below). If solids later needs another field, viscosity changes |
| B. Fixed and driven solids now; material faces and free solids later | Smaller first module. Note: slip length (A53) and the push on fixed and driven solids (A60) need only `contact::Solid` and a span, so they stay in any case; the pre-flight moves more than it must | The first version needs the A24 form (material faces eliminated, liquid slides), which A26 replaced: interim code. Adding unknowns later reopens buffers, estimate, point build, both passes, dots, the block solve and steps 6 to 12, on the CPU and the GPU |
| C. Wait for solids | Real inputs for every test | Materials and solids are two modules away. Pressure's forms for the joint solve stay unused that long. Plan rule 7 already says: hand-built inputs, no stubs |
| D. A neutral folder for all solid coupling records, used by pressure and viscosity | The cleanest names: neither solve owns "what a solid is to a solve" | 64 pressure files change. The viscous half and the pressure half of the coupling are different lists (near faces are a superset of blocking faces); only the free solid's mass and inertia are truly shared. Removes no dependency |

### What A should look like

- One header shared with the GPU, in the operator part, including base and grid only:
  `ViscousMaterialFace { face_piece_index, material_set, face_mass, velocity_before_pressure,
  blocking_face_index }` (the fields of 08:606-611), `FreeSolidForViscousSolve { mass, inertia_at_start,
  origin_at_start }`, `ViscousPushOnSolid { push, turning_push }`.
- No motion before pressure in the free solid record: the joint part reads the six doubles the equations already
  hold (`PressureEquations::free_solid_motion_before_pressure`, `pressure_equations.h:202`). One source.
- Mass and inertia are given twice (to pressure's `FreeSolidInertia` and here). The equations keep only the
  inverse, privately, so the joint part cannot compare them. Accept it and say so: one solids call fills both.
- Slip length stays a span of doubles; free solid motion out is six doubles for each solid (Q5).
- Before the coupled tasks: the independent review of the A24, A26 and A27 derivations that design 06 still lists
  as open (D:1265). It is cheaper than finding a sign fault in a GPU pass.
- Mark each scene of section 7 "runs here with hand-built inputs" or "moves to solids or the step". To move: the
  tilted layer held by friction 0.7 (D:901, needs `CollideSolids`), any scene needing a springy solid's own force.

### How this meets the decoupling choice

The solid coupling has two halves. The viscous half (the liquid sticks: unknown velocities in the drag) belongs
to the operator part and to viscosity's records. The pressure half (blocked areas, pushes) is pressure's, built
and tested; only the joint part touches it, through `CoupledVelocities` and `ComputeCoupledPush`. So the records
header needs no pressure include. Later, design 08's `To...` functions return spans of viscosity's records.

## 5. Recommendation and the changes it implies

Pick: 4.4 A (two parts inside viscosity), the joint solve kept, `pressure::SolvedArrays` written, solids A in the
lean form, diagonal direction first with counts measured (O4 A).

Headers (names follow Q1 with one stem; the coordinator checks them against the glossary):

```text
viscosity/, operator part: no pressure equation, no pressure buffer, no pressure error
  viscosity_error.h        ViscosityError, ViscosityFailure (pressure's five fields, 32 bytes)
  deformation_rate.h, fitted_change.h, viscous_solid_types.h          shared with the GPU
  viscosity_buffers.h, viscosity_memory_estimate.h, viscosity_capability.h, viscosity_advice.h
  rate_points.h            RatePointInputs (geometry, cell amounts, viscosities, solids, slip, the records,
                           face_inertia and velocity_before_pressure as plain arrays), BuildRatePoints
  viscosity_passes.h, velocity_solve.h, viscous_push.h
viscosity/, joint part: the only files that include pressure's CPU-only solve headers
  solve_viscosity_and_pressure.h   ViscosityInputs = the RatePointInputs fields + equations + pressure buffers;
                           SolveViscosityAndPressure(inputs, settings, cancel, buffers,
                             pressure::SolvedArrays& outputs, ViscousCouplingArrays extra = {})
  failure_mapping.h        ToViscosityFailure(PressureFailure), total, a test for each value
```

Dependencies:

```text
base <- grid <- contact, particles <- transfer
pressure            -> base, grid, contact, particles
viscosity operator  -> base, grid, contact, transfer, and pressure's three geometry headers
viscosity joint     -> viscosity operator, pressure (equations, buffers, solve pieces, SolvedArrays)
solids (later)      -> pressure records, viscosity/viscous_solid_types.h
gas, step (later)   -> pressure::SolvedArrays whichever solve ran
```

Pressure tasks, each its own task, placed first:
1. Comments only: `SolvedArrays` and `SolveSettings` say that the joint solve writes and reads them, and what the
   material velocity means there (`pressure_solve.h:55-109`). Needed by Q5.
2. P43-m2, only if O4 picks the scaled ladder. Then it touches `pressure_ladder_cpu.cc`, `pressure_ladder_gpu.cu`
   and `pressure_ladder_steps.h`, and it is a device task. Otherwise drop pre-flight Task 1; P43-m2 stays parked.

Changes to design 06, beyond the pre-flight's list:
- Section 3: the two parts and the include rule; `RatePointInputs` without equations; `ViscosityFailure` in
  pressure's shape; the output signature; `viscous_solid_types.h`; the error for the batched mode (O7).
- Section 4: the solids entries turned round (viscosity owns the records); one true sentence on the ladder (O4).
- Section 5: the stretch point set defined from the geometry; step 11 as O4 decides; A59 text marked as the solids
  group's; the batched paragraph marked deferred while decision 9 stays.
- Section 6: the memory figure (1.09 GB, 2,180 bytes a cell at the syrup sizing).
- Section 7: the A59 and batched tests leave; each scene marked "here" or "later"; every scene test prints its
  outer and inner counts.
- Section 11: decisions for the two parts, the records, the mark, the exclusion flags for free and round solids.

Changes to later designs (text only, at their own pre-flights): 08:507-522, 08:606-626, 08:928-943 (records move
to viscosity; guides owed to pressure and viscosity); 09:431-432 (one output type); 10:1099-1105, 10:1287-1293,
10:1652-1668 (stage 11 call).

Owner answers this changes: Q2, Q4, Q5 and Q7 stand, each with the additions of section 2. Coordinator rulings
Q1, Q3, Q6 and Q8 stand; Q1 and Q8 get one change each; Q1's `sample_weight` goes to the owner.

## 6. Questions the owner must answer

Each question stands on its own. The recommended option is first.

### O1. How far do we separate pressure and viscosity in the code?

The joint solve must call pressure's solve pieces: the physics forces that one tie. The rest of viscosity (rate
points, the viscous passes, the velocity solve, the push on solids) needs only the liquid geometry and arrays.

- **A (recommended). Two parts inside `viscosity/`.** Only `solve_viscosity_and_pressure.*` and the failure map
  include pressure's equations, buffers and solve headers; a rule checks it. No cost in speed or memory.
- B. A, plus a neutral folder for the shared types (`SolvedArrays`, the acceptance settings, the coupling
  records). About 145 files of the finished pressure module change. Names get cleaner; no dependency goes away.
- C. Leave design 06 as it is: one input record with the equations, read by every function.

### O2. Does the viscous step stay one joint solve?

Design 06 solves velocity and pressure together (your answers A5 and A6). A split step (pressure, viscosity,
pressure) would be faster by about the outer iteration count, but wrong within about 6 mm of every surface and
solid for syrup, and it fails the surface tests of design 06.

- **A (recommended). Joint solve only.** With O1 A the split remains possible later as a sequence of calls.
- B. Joint solve now, and plan a later "fast preview" setting that runs the split step from the same parts.
- C. Split step only. Reverses A5 and A6; design 06 sections 5 and 7 are rewritten.

### O3. What happens to the solid terms (A26, A27, A53, A60) while solids is not built?

Design 08 has viscosity read solids' types, which cannot be built in this order. Pressure, in the same place,
declared its own records.

- **A (recommended). Viscosity declares three lean records now** (near material face, free solid, push on a
  solid), reads the motion before pressure from the equations, and the open review of the A24, A26 and A27
  derivations is done before the coupled tasks. Solids later includes that one header.
- B. Fixed and driven solids now, with slip length and their push (A53 and A60 need no solids module); material
  faces and free solids as unknowns move to the solids module. It needs interim code that A26 already replaced.
- C. Build materials and solids first, then viscosity.
- D. A neutral folder for every solid coupling record of pressure and viscosity. 64 pressure files change.

### O4. Which direction does the outer loop take, and does it use pressure's ladder?

The outer loop corrects the pressure along a direction; a good direction means few outer iterations, and each
one costs a whole velocity solve. Design 05 says the joint solve uses pressure's ladder (its coarser sets of
equations) built with a scale. Plan 06 says it uses a diagonal and no ladder. The scaled ladder lacks one check
on its coarse rungs (parked item P43-m2), which pre-flight Task 1 would add, in the wrong files.

- **A (recommended). Diagonal now, as the proof of concept; print outer and inner counts in every scene; decide
  on numbers.** Pre-flight Task 1 is dropped; P43-m2 stays parked.
- B. From the start: one ladder pass on the unscaled equations plus `(2 x viscosity / filled volume) x
  imbalance`. No pressure change. My estimate says few outer iterations at any viscosity; it is not yet checked.
- C. The scaled ladder, as design 05 wrote. Needs P43-m2 first, on the CPU and the GPU. My estimate says it is
  worse than the diagonal for thick liquid in thin streams.

### O5. What does a lift that nearly meets its force target do?

The three exclusions decide what a user can run: a free solid that turns counts as an inclined solid (08:302),
and the design does not say what a sphere or a cylinder counts as. Only one lift has a stated target (5 %, the
driven plate); the round cylinder test accepts 10 %.

- **A (recommended). State one target for each lift in design 06 before the tasks start: 5 % for the driven
  plate as written, 10 % for the tilted plates and the size change. A miss lands known-open.** The inclined lift
  runs first, and design 06 says how the flags treat free and round solids.
- B. Keep 5 % for all three; any miss lands known-open.
- C. Lift whenever the test is stable and within 20 %, with the measured number in `known-open-physics.md`.

### O6. Does `sample_weight`, a word you decided, become `point_weight`?

The glossary lists `sample_weight` as your decided word. The rename to "rate points" would change it.

- **A (recommended). Yes: `point_weight`, and the glossary entry changes in the same task.** One stem,
  `RatePoint`, in every public name of the module.
- B. Rename everything else; keep `sample_weight` as decided.

### O7. Which error does a viscous scene too big for one piece get?

The batched layout is deferred. `BuildViscosityBuffers` must reject `max_loaded_blocks > 0`.

- **A (recommended). An own error, `kSolveInBatchesNotSupported`, listed with the three exclusions and in the
  known-open list.** The CLI can then say "not built yet", not "bad input".
- B. `kBadInput`, as answered.
- C. `kRunOnCallFailed`, as pressure returns for its batched GPU passes.
