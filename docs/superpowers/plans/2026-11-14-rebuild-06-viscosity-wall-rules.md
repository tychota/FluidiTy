# Viscosity (module 6): how to handle viscous shear at solid walls

Date: 2026-12-21. Independent investigation for the owner's choice between options A, B and C.
Read: design 06 (uncommitted), the plan, plan reviews 2 to 5, the ledger, `contact/solid_contact_steps.h`,
`contact/solid_shapes.h`, `pressure/viscosity_geometry.h`, `pressure/geometry_types.h` on `rebuild` (6967caee), and
`main` through `git show`. Two small Python models were run in the scratchpad (a 1D Couette chain, and the round-off
of one test); every other number is worked by hand and marked "my estimate". The literature is quoted from memory.

## 1. Summary and recommendation

- Round 5's rule set is **not closed**. Hand cases found five more gaps (section 2), two of them as serious as C2.
- The plane-wall core of round 5 is sound: with the crossing form the discrete Couette is exact at offsets 0.96 and
  0.32 of a cell. The gaps are at the half-cell offset, in round-off, in the thin layer beside the wall, and in the
  slip length.
- One gap is in every option but C, on lattice walls too: the slip length rule gives a force too small by
  `d / (d + lambda)`. The design's own Navier test would miss its `1e-6` (my estimate: `8e-4`).
- The cause of the repeated edge cases is structural: three different tests decide one fact. Pressure decides
  "solved" by open area, rule (a) decides "missing" by a point, the weight is a volume. Off the lattice they disagree.
- **Recommendation: option D.** B's scope for the edge rule (lattice walls only, `d = h/2`, a short explicit
  "missing" list), a small definition task for it, and off-lattice walls sent to the fitted points that inclined
  solids already need, behind the existing lift (Task 38). No new crossing rule now.
- Expected with D: stick, slip length and the push on solids at every lattice wall from the first commit; off-lattice
  plates about 4 % low at n 32 (model), inside the 5 % target with a thin margin.
- Not recommended: A as written (more rounds likely), C (drops four approved answers and changes the physics).

## 2. Is round 5's closed rule set closed?

Notation: cells of width `h`; a plane wall with normal z at `z_w = (K + theta) h`, liquid below; X faces at centres
`(k + 1/2) h`; edge points at `k h`. An edge point's weight is `4 mu V`, `V` the liquid volume of its four quarters
(`filled_volume_in_cell_eighth`, which is clipped by solids). The force a wall term puts on face `P` is
`mu V (u_P - v) / d^2` (coefficient `0.5 / d` times weight times rate `0.5 (u_P - v) / d`).

**What holds.** For a plane wall the crossing form gives `V = A d` exactly, so the force is `mu A (u_P - v) / d`:
- `theta > 1/2` (Task 38 at 0.53): `P` is face `K`, `d = (theta - 1/2) h`, `V = (theta - 1/2) h A`.
- `theta < 1/2` with (m5) (the plate at 0.51): `P` is face `K - 1`, `d = (theta + 1/2) h`, `V = (1/2 + theta) h A`.
- The 1D model returns the exact stress at 0.53 and 0.51. So C2 **is** fixed by (m5) plus the crossing form, for
  the wall's force. It is not fixed for the layer beside the wall (H3 below).
- Also checked and holding in exact arithmetic: a box edge (the pair along z and the pair along x each find their own
  face), two touching boxes, overlapping solids (first face met), the closed-box corner (`d = h/2`), a free cube on
  the lattice (m3, then `R xi`), a material face at `h/2` (m2), air faces (m4, rule (b)).

**What fails.**

| Id | Case | What happens | Smallest fix |
|---|---|---|---|
| H1 | Wall at the half-cell offset, `theta = 1/2` (n 32: z 0.515625; n 10: a wall at 0.25 or 0.55) | Face `K`'s centre is on the surface, not "strictly inside", so it is read. The edge above has weight 0. No point reads the wall: push 0, the liquid slides. Just above (`theta` up to about 0.503) the weight goes to 0 while `d` is held at `0.05 h`: push 5.9 % low at z 0.5157, 1.2 % low at 0.516 (model). Review 5's "the floor costs at most `0.05 h / H`" is wrong: the cost is `(0.0025 h / eps - eps h) / H`, without bound as `eps = theta - 1/2` goes to 0 | (m5) becomes "centre inside the solid or within `kMinStickDistanceShare x h` of its surface"; the crossing accepts `t <= (1 + share) h`. Model: at most 0.3 % low at every offset |
| H2 | "The point `P + t (F - P) / h` lies on its solid (`ComputeDistanceToSolid <= 0`)" | The hit point is on the face, so the distance is 0 in exact arithmetic and plus or minus one rounding step in doubles. In a model of the box formula 7.8 % of random plate offsets give a distance above 0: the face is rejected and the wall is lost. Task 38's two plates happen to pass. Task 39's square corner (0.1 is not a binary number) is exposed | Test only the two other axes of the solid (the hit point is inside the face's extent), with a stated tolerance |
| H3 | The face beside the wall whose centre is in the solid (`theta < 1/2`; after H1's fix, `theta <= 0.55`) | It is solved (open area above 0), reads no shear across the wall normal, and keeps its own inertia. Review 5 lists it as Open. It is not small: a layer up to `h/2` thick beside about half of all off-lattice walls slides freely. Syrup on a vertical off-lattice wall runs down in that layer; particles there take half or more of their velocity from that face | A wall tie for such a face: one more term `(u_F - v) / (d_tie + lambda)` with its own weight. This is a new rule (see section 3: the literature resets these samples to the solid's velocity each step) |
| H4 | Slip length, every wall, lattice included | Rule (a) changes the rate to `(u_P - v) / (d + lambda)` but keeps the weight `V = A d`. The force is `mu A (u_P - v) d / (d + lambda)^2`, too small by `d / (d + lambda)`. The wall behaves as slip length `2 lambda + lambda^2 / d`. At `d = h/2` that is `2 lambda + 2 lambda^2 / h`, so `lambda = h` acts as `4 h`, and Task 36's case (`lambda = 1 m`, `h = 1/16`) as 34 m. The energy lacks the slip term `(mu / lambda) A u_slip^2` that the design text claims. `CouettePartialSlip_NavierProfile` (`1e-6`): top face force 0.015 Pa where 0.5 Pa is needed; after 10 steps the face is off by about `8e-4` (my estimate). Review 5 checked the rate at the exact profile, not the force balance | Coefficient `0.5 / sqrt(d (d + lambda))`. Force `mu A (u_P - v) / (d + lambda)`, power lost bulk plus slip, 0 at `+infinity`, unchanged at 0. Task 16's 4/3 and 1/6 change |
| H5 | Fitted point, finite slip length | The solid point is one candidate among the sorted positions; moved `lambda` into the solid it sorts later. Task 17's Navier case (`lambda` one cell width): squared offset 2.31 against 0.625 for the small faces below, so the four picks are all faces. The test still passes (a linear field fits through any four), but the plate's push from those cells is 0. From about `lambda > 0.6 h` a fitted wall is free slip | Sort the solid point by its surface position; fit with the moved position. The fitted force with slip stays approximate (as H4): state it as Open |
| H6 | `contact::ComputeFaceDistance` | Real signature: `(SolidPose pose, Vec3 point, FacePlane face_plane) -> DistanceToSolid` (`solid_contact_steps.h:353`), not `(P, face)`. `ToFacePlane` exists for a domain side and a plate side only; a box's six planes are a local table inside the sweep code (near line 1675). For the domain box the distance is positive into the box. A box turned by a quarter turn has own axes that are not the world axes | The rule builds its `FacePlane` values itself, or contact gains a small helper (a change in a finished module). Pick faces by world normal |
| H7 | Thin plate with viscous liquid on both sides | Off the lattice the pair reads across the plate (review 5, M5). On the lattice the build fails with `kLiquidAtEdgeNotConnected` (Task 16's unit). So a baffle in syrup is an error or is invisible to shear | Its own exclusion now; two points per edge later |
| H8 | A fixed axis-aligned solid off the lattice | No flag of 5.7 covers it: `has_driven_solid_through_cells` is for driven solids only. Today a user can run it, and by C2 it gets no stick below half a cell | Any option that keeps an exclusion must widen the flag to fixed solids |

Smaller points: (m5) says "while the other face's centre does not"; two faces both inside one solid are then both
read (acceptable, state it). A size change at a wall goes to the fitted point, so H5 applies. I did not verify which
faces the fitted point may pick near a solid: the design lists every nearby face, `main` listed only open faces
(`main:liquid_adaptive_step_3d.cc:283-296`); a face deep in a moving solid is "given" at a velocity transfer wrote.
The definition task of Task 9 or 14 should pin that.

**Verdict.** Closed for the wall's force on a plane wall away from the half-cell offset. Not closed as a method: H1
and H2 lose walls, H3 leaves a sliding layer, H4 makes every finite slip length wrong. A fixed rule set for
off-lattice walls needs at least four more rules (near-wall face, tolerance, wall tie, slip weight), and none of
them is ported or taken whole from a paper.

## 3. How the literature does it

- **Batty and Bridson 2008** (variational viscosity). Volume weights handle the free surface. Solids are simpler: a
  face whose centre is inside a solid is set to the solid's velocity (a point test, a voxel wall). No distance, no
  slip length. The wall is misplaced by up to about one cell: up to `h / H` in a Couette force, 6 % at n 32.
- **Larionov, Batty and Bridson 2017** (variational Stokes, the family of design 06's joint solve). Liquid and solid
  volume fractions at every sample; the solid's velocity enters through fraction-weighted terms. Partial cells fade
  in smoothly: no "missing" face, no floor. As I recall it supports stick only and is first order at walls.
- **Takahashi and Batty 2020; Takahashi and Lin 2019** (viscous liquid with rigid bodies). Fraction weights again,
  with the solid's six motions coupled through the strain operator, as design 06's `R` does.
- **Gibou and others 2002; Ng, Min and Gibou 2009** (cut cells for pressure, ghost values for viscosity: the closest
  match to design 06). The wall distance is measured along the grid line and floored, exactly rule (a)'s `d`. Two
  differences matter. A velocity sample is an unknown only when its own point is in the liquid, so one point test
  decides everything. And samples on the solid side are reset to the solid's velocity every step, so no layer slides.
- **Slip length** is a Robin condition: a surface term `(mu / lambda) A |u_slip|^2`. Fraction forms do not carry it.

What this says about design 06:
- Rule (a)'s distance is standard and second order. Point-based is reasonable for the distance.
- The trouble is the mix. Pressure's cut cells make a face "solved" when any area is open; the ghost method expects
  the point test to decide. Faces that are solved but have their centre in the solid exist only in the mix. C2 and
  H3 are those faces; C1, I1 and H1 are the point proxies disagreeing with the geometry.
- A fraction-weighted form would remove "missing", the floor and the sliver structurally, at first order in the wall
  position, but it cannot express the slip length (A53) and would be a third new method. Not for this module.
- A third form, a wall term per cell from `liquid_covered_area` (area over distance plus `lambda`), has no missing
  face either and carries slip and the push naturally. It reduces to the lattice rule on the lattice. It is a
  candidate for a later module, not a fix to make now.
- On the lattice all forms agree: `d = h/2`, no partial cell, no sliver. That is where `main`'s only wall row lives
  (`main:viscosity.cc:1290-1327`, `1 / h`), and where the rule is proven.

## 4. Options compared

D is: the edge rule at lattice walls only (as B); a cell that a solid surface cuts away from its face planes gives
fitted points, as an inclined solid does; fixed and driven off-lattice solids are rejected until Task 38's test
passes on the fitted points.

| | A definition task, crossing rule | B lattice walls only | C match `main` | D lattice rule, fitted off lattice |
|---|---|---|---|---|
| Walls a user can run with stick | All axis-aligned, any offset, once Task 38 passes | Lattice walls; off-lattice fixed and driven rejected (flag widened, H8) | None: every wall slides | Lattice walls at once; off-lattice when Task 38 passes |
| Couette force error, plane wall | 0 away from `theta = 1/2`; H1 to H3 open unless fixed | 0 on the lattice | Not applicable | 0 on the lattice; off lattice about `theta (1 + 2 theta) / 4 x h / H`: 4.0 % at 0.53, 0.8 % at 0.51, 1.5 % at 0.515625 (n 32, model) |
| Layer beside the wall | Slides (H3) unless a wall tie is added | No such layer | Everything slides | Tied: the cut cell's fitted point reads its own faces and the wall |
| Slip length | Needs H4's fix | Needs H4's fix | Dropped (A53) | H4's fix on the lattice; approximate at fitted points (H5) |
| New rules beyond `main` | Rule M (5 parts), crossing, floor, plus 4 from section 2 | Rule M without (m5), `d = h/2` | 0 | As B, plus one predicate ("cut cell") |
| More review rounds (my estimate) | 2 or more: five rounds found a new case each, this one found five | 1 | 1 (large rewrite of design 06, 07, 08) | 1 |
| BLOCKED during execution | Likely in the definition task and in 16, 27, 38 | Unlikely | Unlikely | Possible only in Task 38, which may land known open by the owner's rule |
| Tasks | +1 large definition task (22 cases, about 30 with section 2); 16, 17, 27, 38 change | +1 small or folded into Task 14 (about 12 cases); 16 shrinks; 38 lands known open | Removes most of 26 to 30, 32, 37 to 39 | As B, and Task 38 stays: one predicate, three plates |
| Solids and materials modules | Unchanged | Unchanged; the step fills one wider flag | A26, A27, A60 emptied: design 08 must change | As B |
| GPU | A search over solids and faces for every wall pair in the device build | Nothing extra | Less code | Nothing extra: fitted points exist already; more of them, at walls only |
| Lift targets | Driven 5 %: met by the model, if H1 and H2 are fixed | Driven lift not attempted | None left | Driven 5 %: about 4 % at 0.53, thin margin; inclined and size change unchanged |

**A.** The definition task is the right tool, and it would have caught H1, H2 and H6 before code. But the task is
then where the method gets invented. The crossing rule plus the four fixes of section 2 is a new scheme with no
paper behind it as a whole, and H3's wall tie counts some liquid twice. I expect further rounds.

**B.** Small and safe. It already gives more than `main`: stick, slip length and the push at every lattice wall,
including the domain box, fixed boxes on the lattice, and plates moving along their own plane. What it loses is any
axis-aligned wall placed off the lattice, which must now be rejected for fixed solids too (H8).

**C.** A free-slip sphere in syrup feels two thirds of the Stokes drag (`4 pi mu R U` against `6 pi mu R U`), so it
settles 1.5 times too fast. Syrup on a floor spreads without wall shear, far too fast. Coiling and buckling survive.
It drops A26, A27, A53 and A60. I see no reason to choose it: the lattice rule is `main`'s test row made production
and is the part that has held since round 1.

**D.** B, with a cheap attempt at the off-lattice lift. The fitted point has no "missing" face and no sliver: a cut
cell's own faces enter its fit at their liquid-covered open centres, next to the wall point. It is first order, not
exact, because the fitted rates do not balance as the edge rates do. Its risks: the thin margin at 5 %, H5, and
`kTooFewNearbyFaces` in small corners (Task 38 should add a build-only run over random off-lattice boxes). A miss
leaves the exclusion in place, which is B.

## 5. Recommendation and what changes

Choose **D**. If Task 38 misses, the result is B with the numbers on record, and the exact crossing rule (A) or the
per-cell wall term of section 3 becomes its own later piece of work with its own definition task.

Design 06 must say:
1. Step 3, edge point: "...and no cell at the edge is cut by a solid surface", a cut cell being one whose solid
   surface is inclined, round, or axis-aligned away from the cell's face planes. State the test on pressure's
   geometry (open volume and open areas) with one named tolerance, so viscosity and pressure see one set of walls.
2. Rule (a): only a wall on the face plane between `P` and `F`. `d = h/2`, always. The solid is the first face the
   pair axis meets (round 5's I1 form, at `t = h/2`), the hit point tested on the two other axes with a tolerance
   (H2), the lower solid index on a tie. Delete `kMinStickDistanceShare`, `s_Q` and the three "rejected" searches.
3. Rule M: a face is read when it is solved, or is a wall face (open area 0, ends `kLiquidToSolid`, on a fixed or
   driven solid or the domain box). Missing: (m1) no place, (m2) near material face, (m3) in or on a free solid,
   (m4) face inertia 0 and not a wall face. No (m5). One missing: (m2) takes the material stick at `h/2`, the others
   rule (a) then rule (b). Both missing: rule (b). Step 5 narrows "given" to read faces of inertia 0.
4. Slip length: coefficient `0.5 / sqrt(d (d + lambda))` at rule (a) (H4), with the derivation; the stored `R` the
   same. Fitted: sort key at the surface, fit position moved (H5); the fitted force with finite slip listed as Open.
5. 5.7: rename the driven flag to cover fixed and driven solids that cut cells (H8), and say fitted points serve them
   after the lift. Add a thin-plate exclusion (H7) or list it as Open. Decision 46 is rewritten; M1 of review 5 (one
   source for a wall face's velocity) is settled in the same edit.
6. Open: off-lattice material surfaces; a rate point reading two solids; thin plates; first-order off-lattice walls.

The plan must say:
- **New small definition task after Task 14** (Needs 13; Tasks 16, 17, 27 need it): rule M and rule (a) on the
  lattice, as a reference from `contact::Solid` shapes and pressure's geometry, with a hand-worked table of about 12
  cases: channel bottom, x-end bottom, y-side edge, x-end mid-height, closed-box corner, touching boxes, overlapping
  boxes, free cube corner, free cube face-plane pair, near material face, air face, air face on a closed side; plus
  the cut-cell predicate on both sides of its tolerance. Independent Opus review.
- **Task 16**: drop the `w/4` solid and the `0.05 w` case; add the slip coefficient of H4 with a steady check (force
  `mu A U / (H + lambda)` on a short channel); Rejects: the rate form `0.5 / (d + lambda)`.
- **Task 17**: the Navier case must show the plate's point among the four picks and a nonzero push (H5).
- **Task 36**: `CouettePartialSlip_NavierProfile` stays as the end-to-end check of H4.
- **Task 38**: the lift runs three plates (0.53, 0.51, 0.515625) through fitted points, each face started at
  `min(z, z_w) / z_w`, target as the owner sets (Q3); plus the build-only run over random off-lattice boxes.
- **Task 39**: unchanged; its square is on the lattice (state the tolerance that makes 0.1 "on the lattice").

## 6. Questions for the owner

**Q1. Which wall rule does module 6 build?**
The crossing rule for off-lattice walls is not closed after five rounds; this check found five more gaps.
- D (recommended): edge rule at lattice walls only; off-lattice walls use the fitted points behind Task 38's lift.
- B: lattice walls only; off-lattice walls stay rejected; no attempt at the lift now.
- A: definition task first, the full crossing rule with the four extra rules of section 2; expect more rounds.
- C: no wall shear, as `main`; drops A26, A27, A53, A60.

**Q2. The slip length rule gives too little force (by `d / (d + lambda)`). How should it be fixed?**
This holds for every option but C. The design's own Navier test would fail as written.
- Coefficient `0.5 / sqrt(d (d + lambda))` (recommended): exact force and power lost at lattice walls; the stored
  "rate" at a slipping wall is then an energy measure, not the shear rate.
- Slip length 0 or +infinity only for now; finite values rejected as bad input; A53 finishes later.
- Keep the rule and loosen the test: not advised, a 1 m slip length would act as 34 m at n 16.

**Q3. What target lifts the exclusion for solids that cut cells, now that fitted points serve them?**
The model gives about 4 % low at n 32 for the plate at 0.53; the inclined lift, also fitted, has 10 %.
- Keep 5 % (recommended): strict; a miss leaves off-lattice walls rejected, with the numbers recorded.
- 10 %, as the other fitted lifts: almost certain to pass; users get off-lattice walls about 4 % soft.
- 5 % at n 32 and 10 % at n 16, both run: records how the error falls with the cell width.

**Q4. Fixed solids off the lattice are not rejected today. Should they be, until the lift passes?**
A fixed box placed off the cell planes gets wrong stick under any edge rule (none below half a cell, C2).
- Reject them with the driven ones, one flag, one error (recommended): a clear error instead of a silent slide.
- Allow them through fitted points from the first commit, without waiting for Task 38: more scenes, untested force.
- Leave as is: not advised.

**Q5. A thin plate with viscous liquid on both sides fails the build or is ignored. What now?**
On the lattice the edge check returns `kLiquidAtEdgeNotConnected`; off the lattice the shear reads across the plate.
- Its own exclusion with a clear error, listed known open (recommended).
- Build two edge points per split edge now: one more rule and its cases in the definition task.
- Leave it to the existing error: the user sees an internal-sounding message.

**Q6. Where does the exact off-lattice rule go, if D's fitted lift misses or 4 % is not enough?**
- A later piece of work with its own definition task, after the solids module (recommended): by then free and
  turning solids show which cases matter.
- Inside module 6, after Task 40, as an extra task: delays the module.
- Nowhere: off-lattice walls stay first order.
