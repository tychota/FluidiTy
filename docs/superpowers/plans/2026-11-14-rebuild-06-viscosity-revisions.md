# Revisions of the viscosity plan

- 2026-12-21: rewritten whole after the pre-flight (`2026-11-14-rebuild-06-viscosity-preflight.md`) and its
  cross-check (`2026-11-14-rebuild-06-viscosity-crosscheck.md`), with the owner's answers and the coordinator's rulings
  of that day, recorded in design 06 as decisions 34 to 45 and the dated note of its section 11. The plan of 2026-11-14
  (2,252 lines, Tasks 1 to 29 with letters, many dated "Amended" paragraphs) is in the history of this branch. What
  changed and why:
  - **Form.** Pressure's form: Kind, Review, Needs, Touches, Brief, unit and functional tests, `Rejects:` for numerics
    tasks; one checkbox per task; the heading is the commit subject, the number sits on the checkbox line. Paths under
    `src/fluidity/viscosity/` and `tests/viscosity/` (the old plan said `native/fluidity/`). Cut to the 900-line limit.
  - **CUDA deferred at the commit gate** (Task 0, done on `rebuild`). Device tasks are reviewed after the coordinator's
    "CUDA check" (`--speed gpu`); groups of shared-header tasks get one too.
  - **Two parts in one folder** (decision 34): a new rule task (2) in `tools/check_rules.py`; the failure map split in
    two (`failure_mapping.h`, `pressure_failure_mapping.h`, Tasks 6 and 22).
  - **Output** (decision 39): the joint solve writes `pressure::SolvedArrays` and its mark, plus
    `ViscousCouplingArrays`; a comment-only pressure task comes first (1). `SolvedCouplingArrays` is gone.
  - **Solids** (decision 38): three lean records in `viscous_solid_types.h` (Task 26), filled by hand in the tests; the
    review of the A24, A26 and A27 derivations is a definition task (24) with a dense C++ reference, before the coupled
    tasks. Design 08 turned round the same day.
  - **Six free motions** (decision 45): old Task 15c's guided part (A59) moved to the solids group.
  - **Batched layout deferred whole** (decision 40): old Tasks 26, 27, 27a and 28 dropped; `BuildViscosityBuffers`
    returns `kSolveInBatchesNotSupported` (Task 12). Decision 9's order stays.
  - **Outer direction** (decision 36): diagonal, no ladder, counts printed by every scene; the pre-flight's pressure
    task for P43-m2 dropped.
  - **Exclusion lifts** (decision 41): each its own task, inclined first; targets 5 % and 10 %; a miss lands known open.
  - **Names** (decision 42): "samples" became "rate points"; `sample_weight` became `point_weight` (Task 7).
  - **Errors and marks** (decision 43): `kWrongGridVersion`, `kWrongStageOrder`, `kInternalFault`; the pressure map
    total; marks read and written in every stage.
  - **References** (decision 44): one Python reference, for the fit (Task 10); definition tasks before the fit positions
    (9) and the rate point sets (14).
  - **Removed old Task 20** stays removed. The tilted-layer scene of old 15d waits for solids.

  Task numbers, old -> new (new tasks: 0, 1, 2, 9, 14, 22, 24, 26):

  | Old | New | Old | New | Old | New |
  |---|---|---|---|---|---|
  | 1 | 3, 5 | 12 | 18 | 17a | 35 |
  | 2 | 4, 5 | 13 | 19, 20 | 18 | 36 |
  | 3 | 6 | 14 | 21 | 19 | 36 |
  | 4 | 7 | 15 | 23 | 19a | 31 |
  | 4a | 8 | 15a | 25, 29 | 20 | removed (as before) |
  | 5 | 10 (definition: 9) | 15b | 31 | 21 | 37 |
  | 6 | 11 | 15c | 26, 27, 28, 29 (A59: solids group) | 22 | 38 |
  | 7 | 12 | 15d | 31, 32 (tilted layer: later) | 23 | 39 |
  | 8 | 13 | 15e | 30 | 24 | 40 |
  | 9 | 15 (definition: 14) | 15f | 16 (slip in the rate points), 32 (Couette tests) | 25 | 41 |
  | 10 | 16 | 15g | 32 | 26, 27, 27a, 28 | deferred (decision 40) |
  | 11 | 17 | 16 | 33 | 29 | 42 |
  | | | 17 | 34 | | |

- 2026-12-21, **Review 1** (`.superpowers/sdd/2026-12-21-rebuild-06-viscosity/plan-review-1.md` on `rebuild`; fix
  report `plan-fix-1.md` beside it). Every Critical and Important finding and the cheap Minor ones fixed, in the plan
  and in design 06 (decisions 33 and 35 amended, section 3 and section 7 edited), and the 3.6b words of design 08:
  - **Stretch points** (C1, Ruling 17 revised): no equation check; a `kAir` surface cell keeps its stretch points; the
    stretch-match test covers cells with an equation (Tasks 15, 23).
  - **Inputs and records** (I1 to I3, M17): `ViscosityInputs::blocking_material_faces`; the build number read through
    `ComputeFaceInertia`; `FreeSolidForViscousSolve` with `solid_entry` last and the offsets of every record;
    `RatePointInputs` grows in Task 15 (solids, slip length) and Task 26 (the rest, `Needs: 7, 17`).
  - **Operator declarations** (I4): the passes, `SolveVelocity`, `ComputeViscousPushOnSolids` declared in D3.
  - **Tests** (I5, I6, I7, M2 to M7, M13): rule (b) and its errors in Task 16; the grid's whole candidate rule in Task
    9; rigid motion of every rate point (17), power lost on both layouts (18), the given rotation (23); the small-`D`
    advice case; weights with numbers; the one-byte-short test in every build; heavy joint solves functional; "before"
    as Task 23's digests; the push suites in their own file.
  - **Scenes** (I8 to I10, Rulings 23, 24): the cost rule and the BLOCKED rule in the global constraints; every scene of
    Tasks 23, 31, 32, 36 to 40 with its domain, cell width, poses, ends, `dt` and steps; the round and turning solids
    in a new Task 38 after the inclined lift; the plate scenes of the lifts in design 5.7.
  - **GPU** (I11, I13, M11, M14, M15): per-file stack constants with `viscosity_stack_gpu.{h,cu}` as pressure's; the fit
    read through the `NearbyFaceList` (`ComputeFittedChangeFrom`, `kMaxFitPositions = 217`); Task 35 touches the rate
    point and pass device files; the GPU joint solve returns `kRunOnCallFailed` for coupling before Task 35; heavy CUDA
    objects.
  - **Form** (I12, M1, M8, M12): the root `CMakeLists.txt`; the words of the list; the failure map's sources; wrapping.
  - Task numbers: new Task 38; old 38 to 42 are now 39 to 43.
- 2026-12-21, **Review 2** (`plan-review-2.md` on `rebuild`; fix report `plan-fix-2.md` beside it; coordinator
  Rulings 27 and 31 amended, 32 and 33). Every Critical and Important finding, the three review-1 items fixed badly, and
  the Minor ones, in the plan, design 06 (5 "Slip length", 5.7, section 7, decision 33 amended) and design 08 (words):
  - **Walls** (C1, Ruling 32): the domain box has one slip length; a wall with its own is a fixed `contact::Box`, the
    domain box's side there open. `ShearChannelSettings` gets a base box and per-wall slip lengths, and every channel
    is two cells across y, since a channel one cell across between two closed sides is closed whole
    (`pressure/geometry_clip_math.h:325-334`). The Couette, driven plate, neutral cube, cylinder, sheared plate and
    springy-layer scenes follow.
  - **Rigid motion** (I1): on a liquid block in air (`LiquidBlockInAirSettings`), Tasks 15, 17, 18, 23, 27.
  - **Sphere** (I2): the hydrostatic push subtracted; decision 33 amended.
  - **Sizes** (I3, Ruling 27 amended): two inner solves per outer iteration; the settling cube in a 0.1 m box,
    `NearWallCorrectedStokes` a smoke bound, the sphere in a 0.08 m box at dt 0.004, the cylinder at half height;
    Task 23's outer-count probe.
  - **Steps** (I4, Ruling 33): `RunViscousSceneSteps` holds the pose; the neutral cube moves to Task 32; Task 38 is
    round solids only (Task 39 since fix 3).
  - **Order and files** (I5, I6, I7): Task 29 builds the coupled scenes; Task 27 touches the two GPU halves to pass an
    empty value; Task 21's question as step 9.
  - **Minor** (M1 to M12): plate seams; who may rewrite the data file; the push copy as `Buffer<double>`; a CUDA check
    after Task 25; words (`ApplyViscousPushes`, partly filled cell, liquid-covered area, base box); one-step units;
    the size-change forms in Task 40; settings structs; `xi_before` source; the blocking-face gather; Rejects of Tasks
    3 and 4; the scene builders of Task 30.
- 2026-12-21, **Review 3** (`plan-review-3.md` on `rebuild`; fix report `plan-fix-3.md` beside it; coordinator Rulings
  37 and 38). The Critical, the three Important and the seven Minor findings, in the plan, design 06 (5 step 3 rule (a),
  "Slip length", the `LayerInterface_UsesTrueDistance` row) and design 08 (the `ApplyViscousPushes` row):
  - **Corner cells** (C1, Ruling 37): rule (a) asks contact's nearest-solid search from the missing face's plane point,
    not from the partner face; the distance stays the true distance at the partner face. Task 16 gets the corner-cell
    units and a Rejects line.
  - **Solid point at +infinity** (I2, Ruling 38): a solid with slip length +infinity gives the fit no solid point and no
    stick term. Tasks 10 (a Python case) and 17 (a unit) test it.
  - **Step loop** (I1): `RunViscousSceneSteps` is built in Task 23 and extended in Task 29; Task 13 builds the scenes
    only.
  - **Order** (I3): the driven-solid lift is now Task 38 and the round solids Task 39 (they were 39 and 38); Task 39
    needs 37 and 38 and its known-open fallback names both lifts. Task 40 needs 38; Task 41 needs 39; the coverage
    table, Task 25, 41 and 43 follow.
  - **Minor** (M1 to M7): `LiquidBlockInAirSettings {layout, n}` (n 8 for units, 16 for Task 23); Task 29 reuses
    pressure's snow layer and heated pocket helpers; Task 27's scene on the lattice (`kSameSize`, box at (0.4375,
    0.4375, 0.5625)); Task 21's shear wave scene; the cylinder's side box extents; the words `divergence`, `alpha`,
    `tank`; `LayerInterface_UsesTrueDistance` at `w/2` from the face centre.
- 2026-12-21, **Review 4** (`plan-review-4.md` on `rebuild`; fix report `plan-fix-4.md` beside it; coordinator Rulings
  41 amended, 42 and 43). `main` was read first for both wall rules (Ruling 42); it has neither, so design 06 records
  a design change (decisions 46 and 47) in 5 step 3, "Slip length", D3 `deformation_rate.h` and section 7:
  - **Rule (a)** (C1, Ruling 42): the solid is the one the missing face `F` lies deepest in (lower index on a tie);
    `d = max(h/2 + s_Q, kMinStickDistanceShare x h)` along the pair axis, `kMinStickDistanceShare = 0.05`, so slip
    length 0 gives a finite stick term in every closed box. Replaces Ruling 37's search from the plane point and the
    distance at the partner face. Task 16 gets the x-end edges, the closed-box corner unit and the coefficient
    observation; Tasks 3, 7, 30 and 38 follow.
  - **Fitted solid point** (I2, Ruling 42): the nearest solid of finite slip length seen from the covered centre within
    one cell width, projected onto its surface, moved `lambda` into the solid. Task 17's unit gives the plate a finite
    slip length (the point moves to `z = 1 + w`, into the plate; review 4 wrote `1 - w`); Tasks 37 and 39 name the
    mixed cells.
  - **Channel ends** (I1, Ruling 43): no open grid side with a given velocity exists (an open grid edge is air), so a
    face given on a closed side is given in both arrays (`velocity_before_pressure` and `solid_normal_velocity`). The
    global "Scene solids and steps" and every channel scene say so; Task 21's ends hold the decayed profile.
  - **Minor** (M1 to M7): `own_motion_kept` in the advice header comment and the section 7 setups; Task 38's `plate`
    option in `ShearChannelSettings`; slip length 0 for every scene that does not say otherwise; Task 16's coefficient
    observed as stored over `sqrt(dt x point_weight)`; design lines rewrapped; design 08's row with a stale plan task
    number and an old word left to the solids pre-flight (Ruling 41); this file's "Task 38 is round solids only" dated.
    New in Task 13: `ClosedBoxSettings` (Tasks 16, 23).
- 2026-12-21, **Review 5 and wall rules** (`plan-review-5.md` on `rebuild`; the investigation
  `2026-11-14-rebuild-06-viscosity-wall-rules.md` beside this file; fix report `plan-fix-5.md` beside the review; owner
  answers W1 to W6). Design 06 decision 46 is rewritten as option D and supersedes Rulings 37 and 44:
  - **Walls on the cell planes only** (W1): a cell crossed by a solid (`kSolidPlaneTolerance`, read from pressure's
    geometry) gives fitted points; rule M reads or misses each pair face ((m1) to (m4), no (m5), no lower bound on
    `d`); rule (a) takes the solid whose face lies on the face plane through `Q`, `d = h/2`. `kMinStickDistanceShare`
    is gone. New Task 14a (definition, after Task 14; numbered 14a so no task is renumbered): the reference and about
    fifteen hand cases; Tasks 16, 17 and 27 need it and stop BLOCKED on a disagreement. Task 14's scenes add a box off
    the cell planes.
  - **Slip coefficient** (W2): `0.5 / sqrt(d (d + lambda))`, so the force at a slipping wall is exact; the stored rate
    there is an energy measure. Task 16 gets `NavierSlipForce_IsMuAUOverHPlusLambda` and the new `4 / sqrt(3)` and
    `1 / (2 sqrt(3))` values; Task 32's Navier test is the end-to-end check. The fitted solid point sorts by its
    surface point (`NearbyFacePosition::sort_key`, H5): Tasks 10 and 17.
  - **Solids through cells** (W3, W4): `kSolidThroughCellsNotSupported` and `has_solid_through_cells` for fixed and
    driven solids, defined on the solids' planes with the round-off rule (Task 11); Task 38 runs three plates (0.53,
    0.51, 0.515625) through fitted points at 5 % each, plus a build-only run over random boxes.
  - **Thin solids** (W5): `kThinSolidNotSupported` and `has_thin_solid_in_viscous_liquid`, not lifted, known open
    (20 errors: Tasks 6 and 11). **Later work** (W6): the exact rule off the cell planes, in design 06's Open list.
  - **Review 5 findings:** C1 (rule M), I2 (the material stick at `h/2`, `LayerInterface_StickAtHalfWidth`), M1 (a
    solid-flow face read at its solid flow; `SolidFlowFace_ReadAtSolidFlow`), M2 (Task 39's square corners take edge
    points), M3 (this file's long lines), M4 (Task 16's surface edge on `LiquidBlockInAirSettings` n 10); C2, I1, M5
    and M6 no longer apply under D or became the thin-solid exclusion. A fitted point reads only rule M's read faces.
- 2026-12-21, **Review 6** (`plan-review-6.md` on `rebuild`; fix report `plan-fix-6.md` beside it; coordinator Rulings
  51 to 54). W1 to W6 were found applied; four Important and eight Minor findings fixed:
  - **I1** (Ruling 51): Task 30 and 32's neutral cube is centred at `9.5 w` (faces on the planes 8 w and 11 w), so its
    cells take edge points; 0.1 rad/s, 5,832 cells and about 53 s are unchanged; Task 32 checks the box first.
  - **I2** (Ruling 52): Task 13's scenes set a distance within `kSolidPlaneTolerance x w` of 0 to exactly 0
    (`FloatingCube_FacesAtNonBinaryPlanesClosed`); Tasks 32 and 39 check that the box faces are closed and its cells
    `kSolid`; Task 14a states its tolerance cases after the snap and adds the settling cube's 0.04 m plane; design 06's
    Open list says pressure's geometry tests exact zero, so production planes at non-binary coordinates need the snap.
  - **I3** (Ruling 53): Task 14a needs 14 and takes plain lists (free solid indexes, near face places) and its own
    result record; the interface (`EdgeRuleScene`, `FaceClass`, `EdgeRuleResult`, `CheckEdgeRules`) is in design
    section 7; Tasks 16, 17 and 27 adapt to it. M5 with it: Task 14 declares the crossed-cell function 14a calls.
  - **I4** (Ruling 54): the flat ends of a world-axis `kCylinder` are rule (a) candidates (design step 3); Task 14a has
    a cap case.
  - **M1** Task 17's key (third, after the cell's own two X faces at 0.25). **M2** Task 38's build-only run is the
    design's (20 channels n 32, boxes 1.5 to 4 cells). **M3** Task 27's layer lists every face within `kFitReach`.
    **M4** "wall face" became "solid-flow face"; the files, `edge_rules_reference`, `edge_rules.test.cc`,
    `edge_rule_cases.txt`, and the tests `SolidFlowFace_ReadAtSolidFlow`, `CornerCell_PicksBaseNotDomainSide`.
    **M6** a forbidden word in design 06 and this file's long lines. **M7** left to the solids pre-flight (Ruling 41).
    **M8** the thin-solid
    wording. The plan's paragraphs were rewrapped and the coverage table merged to stay within 900 lines.
- 2026-12-21, **Review 7** (`plan-review-7.md` on `rebuild`; fix report `plan-fix-7.md` beside it; coordinator
  Rulings 52 and 53 extended). 0 Critical; three Important and the cheap Minor findings fixed:
  - **I1** (Ruling 52 widened): Task 13 states the plane rule once (every viscosity scene with a solid plane, built on
    pressure's builders too, snaps a distance within `kSolidPlaneTolerance x w_min` to exactly 0 with
    `SnapSolidDistance`, then runs Task 32's pre-check); Task 29's free box is built with
    `BuildEquationSceneFromFunctions` and the snap; Tasks 32 and 39 point at the rule; design 5.7 and Open say the same.
  - **I2** (Ruling 53): `EdgeRuleScene` takes the grid, pressure's geometry and `EdgeRuleSolid` records
    (builder-neutral);
    `MakeEdgeRuleScene(ViscousScene)` and `BuildRandomGridEdgeRuleScene` are in Task 14a's Touches;
    `LiquidBlockInAirSettings` gets `solids` (Task 13) for Task 27's free box; `RateEdge`, the derivative `Axis` and
    the `absl::StatusOr` result are named in design section 7.
  - **I3** (Ruling 53): Task 17 `BuildRatePoints, FittedPointsReadOnlyReadFaces` compares every fit's faces with
    `ComputeReadFaces`; design section 7 has the row.
  - **Minor:** m1, m2 long and double-space lines; m3 failure statuses, comparison tolerance and the no-solid result in
    design section 7; m4 `wall` in the banned sense renamed (`NavierSlipForce_IsMuAUOverHPlusLambda`, "slip term",
    "Scene solids and steps", "box sides"); m5 `w_min`; m6, m7, m8, m9 Task 14a's cases (Task 36's layer built by the
    test, fixed and free cap cylinder, dyadic box planes, 1.5 cell widths). To stay within 900 lines the plan's
    coverage table and later-modules list were merged and shortened.
- 2026-12-21, **Review 8** (`plan-review-8.md` on `rebuild`; fix report `plan-fix-8.md` beside it). 0 Critical; one
  Important and the Minor findings fixed:
  - **N1:** Task 29's box scene keeps only the layer's top faces from `BuildBlockingMaterialFacesForTest` (erase each
    entry whose face position z is not `kSnowTopHeight`) and runs the closed-face pre-check on the box, which now also
    requires that no blocking face lies beside a box cell.
  - **m-a:** the pre-check is `CheckSolidFacesClosed(scene, solid_id)` of `viscosity_scenes.h`, defined in Task 13;
    Tasks 29, 32 and 39 call it.
  - **m-b:** the two edge-rule scene builders return an owning `EdgeRuleSceneData`; `is_free` comes from the settings'
    free solids (plan Task 14a, design section 7).
  - **m-c, m-d, m2, nit:** `RigidRotationWithBox_...` back in the coverage row "25, 27, 28"; the design lines the
    renames pushed past 120 columns rewrapped; the double space at `rate_point_steps.h` removed; `:609` is `:607`.
    To stay within 900 lines the plan's paragraphs were rewrapped and a few phrases shortened.
