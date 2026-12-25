# Viscosity module design

Status: updated 2026-11-14 with the owner's answers (`owner-answers.md`) and `changes-to-apply.md`. Module 6 of
the rebuild. Names shared between modules are fixed in `shared-interface.md`. Brought in line on 2026-11-14 with
the decisions recorded in `plan-decisions.md` and the viscosity and pressure plans (A15 batched solves, A17, the
A18 restriction on the joint solve, and the plan decisions); section 11 lists each one with its source. Updated
again on 2026-11-14 for owner answers A24 (the joint solve carries blocking-material faces and sealed gas; the A18
restriction is withdrawn; no snow exclusion) and A25 (what counts as viscous; the viscous effect per step), and then
for A26 (a viscous liquid sticks to snow and springy solids, whose face velocities beside it are unknowns) and A27
(free solids in the solve; no exclusion by material). Updated on 2026-12-21 against the code as built (pre-flight
and cross-check of that date, the owner's answers of that date): decisions 34 to 45 and the dated note in section 11.

## 1. Purpose

A thick liquid such as syrup resists being sheared or stretched: neighbouring parts of the liquid drag on each
other until they move together. This module measures how fast the liquid is being deformed at many small rate
points of the grid, and solves for the face velocities at the end of the step in which that drag has acted. It
solves this together with the pressure, because at a liquid surface and between two liquids of different
viscosity the drag and the pressure balance each other and cannot be found one after the other.

Owns: the deformation-rate points on a mixed-size staggered grid (where they sit, which faces they read, their
point weights); cell and edge viscosity from the ingredients; the conditions at solids and at the liquid
surface; the velocity solve `(face mass + step_duration x drag) velocity = momentum`; the outer loop that
finds the pressure consistent with that velocity solve; `SolveViscosityAndPressure`, the one solve of velocity
and pressure for every scene with a viscous ingredient (owner A5, A6: in such a scene `pressure::SolvePressure`
is not called); the records of solids beside a viscous liquid (decision 38); the viscosity capability check and its
exclusions.

Limits: melting of snow by liquid water is not modelled, so liquid-on-snow scenes are supported mechanically but are
not checked against measurement (owner note, 2026-11-14).

Does not own: open areas, liquid volumes, the liquid surface, surface tension, the pressure equations and their
stop rule (pressure); `pressure::SolvePressure`, the solve for scenes with no viscous ingredient (pressure);
grid layout and neighbour lookup (grid); ingredient amounts per cell (particles and transfer); snow response
(materials); solid shapes and motion (contact, solids); guided free solids (the solids group, decision 45); the
fixed-tree reduction utilities (Foundation `base/`, see section 4).

## 2. What exists today

All paths in this section are on `main` (read with `git show main:<path>`). Y-up matters in three places only: cells are
ordered by `(z, y, x)` keys (`viscosity.cc:57`), the domain box floor is the low Y side
(`liquid_adaptive_step_3d.cc:51-53`), and the traction fixtures shear along Y
(`native/tests/mac_viscous_traction_cases.h`). The operator itself has no preferred axis.

| Where | What it does | What is wrong |
|---|---|---|
| `native/src/viscosity.cc:764-935` `AssembleMacStrain` | Same-size grid. Three normal entries per cell (two faces, `-1/h, +1/h`, weight `2 mu V`). One shear entry per cell edge with four complete cells (four faces, `0.5/h`, weight `4 mu V`). Edge viscosity is the harmonic mean of four cells (`:92-102`); with partly filled cells it is volume-weighted over the four cell quarters, `4 V^2 / sum(V_q / mu_q)` (`:115-148`). | Exponent-separated arithmetic (`FactorProduct`, `ScaledProduct`, `StrainWeight3D`, `:36-55, 150-158`) exists only for the "representable" checks the owner dropped (naming review 7.4). |
| `viscosity.cc:965-1194` `AssembleCutCellStrainWithBoundary` | Shear entries at edges with missing cells. Checks the liquid quarters around the edge are connected through open faces (`:973-995`), then moves each derivative to the nearest face pair that shares an open connection (`:999-1045`). | Runs only with no solid or the axis-aligned domain box (`liquid_substep_3d_cpu.cc:657-662`). Adds no shear entry at a solid, so domain box sides are free-slip. |
| `viscosity.cc:1290-1327` `MakeMacTangentialWallStrain3D` | Half-cell shear entry at a flat grid-aligned solid: coefficient `-/+ 1/h`, prescribed part from the solid's tangential speed. | Called by tests only. The production same-size path never sticks liquid to a solid. |
| `native/src/liquid_substep_3d_cpu.cc:540-700` `ProjectUniformViscosity` | Measures liquid volume per cell eighth, replaces `1/h` by `1/(open extent)` in domain box cells (`:690-698`), then calls the coupled solve. | Third place that edits normal entries. |
| `native/src/liquid_adaptive_step_3d.cc:98-173` `FitFaceGradient`, `:178-247`, `:251-437` | Mixed sizes. Normal entries are the finite-volume sum over up to four face pieces per side, coefficient `sign x open_area / wet_volume`, weight `2 mu wet_volume`; the three entries sum to the pressure flow imbalance (`:331-370`). Shear entries sit at cell centres (weight `4 mu wet_volume`) and use an exact fit through the four nearest independent face positions, including wet-solid centroids that carry the solid velocity (`:279-302`). | One constant viscosity only (`:261`). `FitFaceGradient` scans every face of the grid for every cell (`:112-125`) and allocates. Unrelated to the same-size rule, so the two paths give different answers on the same same-size grid. |
| `viscosity.cc:1331-1511` velocity solve | `(M + dt E^T W E) u = rhs` by conjugate gradients with a diagonal scaling. Entries are stored as `sqrt(dt W) x coefficient` so operator and diagonal share coefficients (`:1360-1406`). Stops at `1e-10 x max|rhs|`, at most 256 iterations, and recomputes the true error before it accepts (`:1485-1502`). | Scatter form (`:1424-1433`): one loop adds into many faces, which cannot run in parallel in a fixed order. |
| `native/src/mac_viscous_pressure_3d.cc:151-461` `SolveCoupled` | Outer loop on pressure. Face inertia `dt A / scale` and surface pressure lift (`:189-206`); pressure diagonal uses the viscous diagonal (`:208-230`); prescribed faces eliminated into the right-hand side (`:232-252`); each iteration solves the velocity, measures the physical flow imbalance (`:82-134`), and keeps up to 32 measured responses (`:393-459`). Affine wall and source terms are added only for the physical candidate, never for a search direction. | Six public entry points for one solve (`mac_viscous_pressure_3d.h`). `CompensatedSum`, per-product representable checks, strain entries re-indexed by binary search on every solve (`:60-80`). |
| `native/cuda/viscosity_velocity_block_3d.cu:44-126` | The same velocity solve on the GPU. | Launched as `Solve<<<1, 1>>>`: the whole solve runs on one GPU thread (CUDA report 8.1). `viscosity_velocity_block_3d_host.cc:70-87` allocates and synchronises on every inner solve, so the outer loop crosses to the CPU each time (CUDA report 8.3). |
| `viscosity.cc:197-760, 1651-1719` `ViscousStep`, `AssembleMacStrain2D` | Dense 2D solve, at most 64 unknowns, explicit or implicit chosen by a rounded-up spectral bound. | 2D and certificate machinery; not used by the step. |
| `liquid_substep_3d.cc:1653-1659`, `liquid_eos_sensor_3d.cc:132, 254-349` | Cell viscosity is the volume-weighted mean over ingredients; cells with no rate point take the nearest same-liquid value. | Lives in a pressure-law file. |
| `liquid_substep_3d.cc:1762-1771, 2887-2908`, `liquid_adaptive_step_3d.cc:461-472` | Capability exclusions (listed in 5.7). | Returned as four different status codes, some with empty messages. |
| `reference/.../viscosity.py`, `traction.py`; `proofs/Fluidity/Viscosity.lean` | 2D dense reference and the two traction fixtures; energy identities and the trace bound. | 2D only; the proofs mostly concern the explicit branch. |

The old paper (`docs/papers/fluidity-method.typ:219-234`) still describes viscosity then pressure as two steps
with a coupled solve as a fallback. The code moved on: whenever viscosity is positive the step calls the
coupled solve (`liquid_substep_3d.cc:2180`) and the viscosity stage is an empty marker (`:1619`).

## 3. Public interface

Folder `src/fluidity/viscosity/`, namespace `fluidity::viscosity`. Functional tests are in `tests/viscosity/`; shared
test code is in `src/fluidity/viscosity/testing/` (library `fluidity_viscosity_test_support`). Every name below is NEW
unless marked; `SolveViscosityAndPressure` (owner A6, replaces `ApplyViscosity`), `open_area`, `cell_eighth`,
`squeeze_allowance`, `flow_imbalance`, `SolidVelocitySample`, `Inputs`/`Settings`/`Result`, `deformation_rate`,
`stretch`, `shear` (owner A4) and `point_weight` (owner, 2026-12-21; replaces the decided `sample_weight`) are DECIDED.

**Two parts (decision 34).** The folder holds two parts. The *operator part* builds the rate points, applies the two
passes, solves the velocity, and finds the power lost and the push on every solid. It reads the liquid geometry and
plain arrays, and includes from pressure only `geometry_snapshot.h`, `geometry_types.h` and `viscosity_geometry.h`.
The *joint part* is `solve_viscosity_and_pressure.*` and `pressure_failure_mapping.h`. It alone includes pressure's
equations, buffers, solve pieces, `pressure_solve.h` and `pressure_error.h`. The rule `viscosity-pressure-include` of
`tools/check_rules.py` checks it for every file of the folder but tests and `testing/`. Pressure and transfer include
nothing of viscosity. A split step (viscosity, then pressure) stays possible later as a sequence of calls; it is not
built (decision 37).

| File | Part | Kind | Content |
|---|---|---|---|
| `viscosity_error.h` | operator | shared | `ViscosityError`, `ViscosityFailure` |
| `viscosity_error_message.h` | operator | CPU only | `ToMessage`, `ToName` |
| `failure_mapping.h` | operator | private | `ToViscosityFailure` of `BufferError`, `GridFailure`, `RunOnError` |
| `deformation_rate.h` | operator | shared | rate point types, weight formulas, mixture viscosity, `ComputeViscousEffectPerStep` |
| `fitted_change.h` | operator | shared | `NearbyFacePosition`, `FittedChange`, `ComputeFittedChange` |
| `viscous_solid_types.h` | operator | shared | `ViscousMaterialFace`, `FreeSolidForViscousSolve`, `ViscousPushOnSolid` (decision 38) |
| `viscosity_advice.h` | operator | CPU only | the advice constants and numbers (A57) |
| `viscosity_capability.h` | operator | CPU only | `ViscositySceneSummary`, `CheckViscosityCanRun` |
| `viscosity_buffers.h` | operator | CPU only | `ViscosityBufferSettings`, `ComputeViscosityBufferBytes`, `ViscosityBuffers`, `BuildViscosityBuffers` |
| `viscosity_memory_estimate.h` | operator | CPU only | `BuildViscosityMemoryEstimate` |
| `rate_points.h` | operator | CPU only | `RatePointInputs`, `BuildRatePoints`, `RatePointsSnapshot`, `ReadRatePoints` |
| `viscosity_passes.h` | operator | CPU only | `ComputePowerLostToViscosity`; the two passes, declared for tests |
| `velocity_solve.h` | operator | CPU only | `VelocitySolveSettings`, the inner solve, declared for tests |
| `viscous_push.h` | operator | CPU only | `ComputeViscousPushOnSolids`, declared for tests |
| `solve_viscosity_and_pressure.h` | joint | CPU only | `ViscositySettings`, `ViscosityInputs`, `ViscousCouplingArrays`, `ViscosityResult`, `SolveViscosityAndPressure` |
| `pressure_failure_mapping.h` | joint | private | `ToViscosityFailure(pressure::PressureFailure)` |
| `<name>_cpu.cc`, `<name>_steps.h`, `<name>_gpu.{h,cu}` | as `<name>.h` | private | the two halves and their shared steps |

```cpp
// viscosity_error.h
// Values keep their numbers; kInternalFault and kOutOfMemory stay the last two. 20 values (decisions 43, 46).
enum class ViscosityError : std::uint8_t {
  kNone,
  kBadInput,                   // A count or value is out of range or not finite; a needed input is null or has the
                               // wrong size (geometry cell_eighths or face_piece_centres, pressure_buffers, a span of
                               // ViscousCouplingArrays or of pressure::SolvedArrays); the solve's block_range is not
                               // every block of the grid; ViscosityInputs carries face_inertia or the free solids'
                               // motion before pressure (the solve takes both from the equations, decision 38); a
                               // ViscousMaterialFace that disagrees with its BlockingMaterialFace; a
                               // ViscosityInputs::blocking_material_faces span whose size is not the equations'
                               // blocking_material_face_count; a nonzero solid_slip_length entry of a free solid.
  kWrongGridVersion,           // An input was built for another grid version or block count (decision 43).
  kWrongStageOrder,            // An input's validity mark is 0 or names another try or build: the geometry, the cell
                               // amounts, the equations' step_try, the rate points the buffers hold. Equations of
                               // another build: the first pressure piece the joint solve calls (ComputeFaceInertia)
                               // returns pressure's kWrongStageOrder, mapped one to one (viscosity cannot read the
                               // pressure buffers' build number).
  kTooFewNearbyFaces,          // A fitted shear point found fewer than four independent face positions.
  kLiquidAtEdgeNotConnected,   // Liquid quarters around an edge do not touch through an open face.
  kNoFacePairForShear,         // An edge point with positive weight has no usable pair of faces.
  kNotFinite,                  // A weight, coefficient or solver value became infinite or NaN.
  kVelocitySolveDidNotConverge,   // The inner solve used all its iterations. Shorten the step.
  kPressureSolveDidNotConverge,   // The outer loop used all its iterations or found no usable direction.
  kBuffersTooSmall,            // More rate points or coefficients than the buffers were built for.
  kRunOnCallFailed,            // CheckCanRunOn failed for the chosen processor, or a call to it failed.
  kCancelled,                  // *cancel_requested was set; no output was written.
  // Not built yet (5.7). Each of the first three stays until its force test meets its target; a miss leaves it in
  // place with the test known open. (A24 removed kSnowNotSupported and A27 kFreeSolidNotSupported.)
  kSolidThroughCellsNotSupported,  // A fixed or driven solid's surface crosses cells of viscous liquid away from
                                   // their face planes, or a driven solid leaves them (5.7 flags, decision 46).
  kInclinedSolidNotSupported,  // A solid surface that is not axis-aligned touches viscous liquid (5.7 flags).
  kSizeChangeNotSupported,     // The liquid surface, a solid or a viscosity change touches a size change.
  kThinSolidNotSupported,      // A plate or box thinner than a cell has viscous liquid on both sides (5.7; not
                               // lifted in this module, decision 46).
  kSolveInBatchesNotSupported, // BuildViscosityBuffers: max_loaded_blocks > 0. The batched layout is deferred
                               // (decision 40); a viscous scene must fit in one piece.
  kInternalFault,              // A state no input produces: a fault in FluidiTy, not in the scene (plan rule 8a).
  kOutOfMemory,                // BuildViscosityBuffers could not take a piece of its RunMemory
                               // (BufferError::kRunMemoryTooSmall); or, on the GPU, a pressure piece the joint solve
                               // calls could not allocate its one-entry failure record (pressure ledger Ruling 12).
                               // magnitude = bytes asked. Viscosity's own GPU halves keep their status record in the
                               // buffers and never return it.
};

// The five fields of pressure::PressureFailure, laid out alike (32 bytes; error at 0, cell_index at 4,
// face_piece_index at 8, magnitude at 16, limit at 24), so a pressure failure carries over field by field and the
// GPU status record has one form (decision 43).
struct ViscosityFailure {
  ViscosityError error = ViscosityError::kNone;
  grid::CellPlaceIndex cell_index{.value = grid::kNoIndex};        // The first failing cell, or kNoIndex.
  grid::FacePlaceIndex face_piece_index{.value = grid::kNoIndex};  // The first failing face piece, or kNoIndex.
  double magnitude = 0;   // What was measured, in the unit named beside the error. For kOutOfMemory: bytes.
  double limit = 0;       // What was allowed, in the same unit, or 0.
};
```

The failure reported is the one with the smallest key: the pass (from 1, in the CPU half's order), then the item
(cell, face piece or rate point, ascending), as pressure's keys.

`ToViscosityFailure(pressure::PressureFailure)` (`pressure_failure_mapping.h`, joint part) is total. The table comes
from the `Fails:` lists of the pieces the joint solve calls (`coupled_solve_pieces.h`, `flow_imbalance.h`, as built):

| `PressureError` | `ViscosityError` | Why |
|---|---|---|
| `kBadInput`, `kWrongGridVersion`, `kWrongStageOrder`, `kNotFinite`, `kCancelled`, `kRunOnCallFailed`, `kInternalFault`, `kOutOfMemory` | the same name | one fault, one stable name across modules |
| `kNotConverged` | `kPressureSolveDidNotConverge` | `CheckFlowImbalance`'s "not yet"; mapped only when the outer loop stops |
| `kParticlesNotGrouped`, `kSurfaceDirectionUnclear`, `kCellSplitBySolid`, `kStepTooLongForSurfaceTension`, `kStepTooLongForAirPocket`, `kAirPocketFateUnknown`, `kPressureLawOutOfRange`, `kSealedBlobVolumeMismatch`, `kEquationsNotPositive` | `kInternalFault` | no piece the joint solve calls lists it under `Fails:` |
| `kNone` | none | a debug assertion; `kInternalFault` in a release build |

The indexes, `magnitude` and `limit` carry over. A value a legal scene can reach never maps to `kInternalFault`.

```cpp
// deformation_rate.h
inline constexpr int kMaxFacesPerRatePoint = 8;      // Four face pieces on each side of a big cell.
inline constexpr int kMaxRatePointsPerCell = 15;     // 3 stretch + 12 shear.
// No unit. A share of a cell width, a cell volume or a face area (D5 step 3, decision 46). A solid plane within this
// share of a cell width of a cell face plane lies on it (round-off of a position such as 0.1, not a binary number); a
// cell whose open volume share, and every face piece whose open area share, lies within it of 0 or 1 is not crossed
// by a solid; a face piece whose open area share is at most it is closed for the rate points.
inline constexpr double kSolidPlaneTolerance = 1.0e-9;

enum class RatePointKind : std::uint8_t {
  kStretch,      // Rate of stretch along one axis, at a cell. Papers: normal strain rate.
  kEdgeShear,    // Rate of shear between two axes, at a cell edge shared by same-size cells.
  kFittedShear,  // Rate of shear between two axes, at a cell centre, from a local fit.
};

struct FaceCoefficient {
  grid::FacePlaceIndex face_piece_index{};  // Valid for one grid version only.
  double coefficient = 0;                   // 1/m. Multiplies the face velocity.
};

// One entry of the deformation rate measured at one place. Papers: one matrix row of the strain operator. 40 bytes.
struct DeformationRatePoint {
  RatePointKind kind = RatePointKind::kStretch;
  Axis first_axis = Axis::kX;
  Axis second_axis = Axis::kX;          // Equal to first_axis for kStretch.
  grid::CellId cell{};                  // Stable id of the active cell the rate point belongs to.
  std::int32_t first_coefficient = 0;   // Index into the coefficient array.
  std::int32_t coefficient_count = 0;   // 1..kMaxFacesPerRatePoint.
  double point_weight = 0;              // kg m2/s. 2 x viscosity x volume, doubled for shear.   DECIDED word
  double rate_from_solids = 0;          // 1/s. The part of the rate fixed by known velocities.
};

// kg m2/s. Weight of a stretch point.
FLUIDITY_CPU_AND_GPU double ComputeStretchWeight(double viscosity, double filled_volume);
// kg m2/s. Weight of a shear point over four volumes with four viscosities; zero if any wet part has none.
FLUIDITY_CPU_AND_GPU double ComputeShearWeight(const double filled_volume[4], const double viscosity[4]);
// Pa s. Volume-weighted mean over the ingredients of one cell.
FLUIDITY_CPU_AND_GPU double ComputeMixtureViscosity(const double* ingredient_volume,
                                                    const double* ingredient_viscosity, int ingredient_count);
// NEW (A25). No unit: viscosity (Pa s) * step_duration (s) / (density (kg/m3) * cell_width^2 (m2)); papers: the
// diffusion number. Example: 1e-3 Pa s, 0.01 s, 1000 kg/m3, 0.01 m gives 1e-4. Read by the step's planner only.
FLUIDITY_CPU_AND_GPU double ComputeViscousEffectPerStep(double viscosity, double step_duration, double density,
                                                        double cell_width);
```

```cpp
// fitted_change.h
inline constexpr double kFitReach = 1.5;            // Cell widths, equal to grid::kWeightCurveReach.
inline constexpr double kFitIndependence = 1.0e-4;  // Cell-width units; main:native/src/liquid_adaptive_step_3d.cc:132.
// The most positions one fit reads: every face grid::FindNearbyFaces can list, and the cell's solid point.
inline constexpr int kMaxFitPositions = grid::kMaxNearbyFaces + 1;  // 217.
struct NearbyFacePosition {
  grid::FacePlaceIndex face_piece_index{};   // Or grid::kNoIndex for a solid surface point with a known velocity.
  Vec3 offset{};                             // Cell widths, from the cell centre. The fit and its tests read it.
  // Cell widths squared, the sort key: |offset|^2 for a face; for the solid point, the squared offset of its surface
  // point before the slip length moves it, so a slip length does not push it out of the four picks (decision 46).
  double sort_key = 0;
};
struct FittedChange {
  FaceCoefficient per_axis[3][4];  // d(face velocity)/d(axis), four coefficients each, 1/m.
};
// Picks four positions and fits the exact linear change through them (the choice among the candidates is main's):
// candidates sorted by sort_key, ties by lower face place index (a solid point, kNoIndex, after every face of the
// same key); the base is the first; the second is the first candidate whose squared distance from the base
// is at least kFitIndependence; the third the first whose squared cross product with the second's offset (both from
// the base) is at least kFitIndependence; the fourth the first whose triple product with those two offsets is at least
// kFitIndependence in magnitude. All measures are on offsets in cell widths. Fails
// kTooFewNearbyFaces when no such four exist; position_count outside [0, kMaxFitPositions] is kInternalFault. The
// Python reference reference/viscosity/fitted_change.py pins the choice and the fit exactly (decision 44).
// The candidates are grid::FindNearbyFaces's for the axis at the cell centre: the face pieces of the cell or of a cell
// touching it, whose size level is the cell's minus 1, the same or plus 1, and whose centre x_f satisfies -1.5 h <
// x_f - x_p <= 1.5 h on each axis, tested in whole quarter widths (grid/nearby_face_weights.h); each enters at its
// liquid_covered_open_centre; the rate point steps pass only the faces rule M of D5 step 3 reads (solved faces and
// solid-flow faces), so a face in air, in a solid or on a free solid never enters. Not as main: main scanned every open
// face of the grid, of any size level, with the closed window |x_f - x_p| <= 1.5 h
// (liquid_adaptive_step_3d.cc:112-125); the sets differ at a face exactly 1.5 h on the low side of the point on an
// axis and at faces two size levels away.
FLUIDITY_CPU_AND_GPU ViscosityError ComputeFittedChange(const NearbyFacePosition* positions, int position_count,
                                                        double cell_width, FittedChange* fitted_change);
// The form the rate point steps call: position i (0 <= i < position_count) is read_position(i), a NearbyFacePosition,
// so a thread holds its grid::NearbyFaceList (888 bytes) and the solid point, never an array of kMaxFitPositions
// positions (8,680 bytes). Each pick is the smallest (sort_key, face place index) among the candidates that pass
// its test, which is the first such candidate of the sorted order, so nothing is sorted and the four, and every bit of
// the result, equal the array form's. The array form calls it.
template <typename ReadPosition>
FLUIDITY_CPU_AND_GPU ViscosityError ComputeFittedChangeFrom(int position_count, ReadPosition read_position,
                                                            double cell_width, FittedChange* fitted_change);
```

```cpp
// viscous_solid_types.h (shared; operator part; includes base and grid only). Solids converts into these records
// when it is built and includes this header (decision 38). Tests build them by hand.
inline constexpr std::uint32_t kNoBlockingFace = 0xFFFFFFFFU;
// One face piece of a blocking material set within kFitReach cell widths of the centre of a cell with
// filled_volume > 0: a velocity unknown of the joint solve (5, "Velocity unknowns"). Sorted by face_piece_index,
// then material_set. 32 bytes: face_piece_index at 0, material_set 4, face_mass 8, velocity_before_pressure 16,
// blocking_face_index 24, 4 bytes of tail padding (never compared by memcmp).
struct ViscousMaterialFace {
  grid::FacePlaceIndex face_piece_index{.value = grid::kNoIndex};
  std::uint32_t material_set = 0;           // Index into the step's blocking sets, as BlockingMaterialFace's.
  double face_mass = 0;                     // kg, > 0.
  double velocity_before_pressure = 0;      // m/s along +axis, after forces and solid contact.
  std::uint32_t blocking_face_index = kNoBlockingFace;  // Its pressure::BlockingMaterialFace entry, or none.
};
// One free solid of the try, in pressure::FreeSolidPush::solid_index order, with its six free motions (V, then
// Omega about origin_at_start). No motion before pressure: the joint part reads the six doubles the equations hold
// (PressureEquations::free_solid_motion_before_pressure). Mass and inertia are also given to pressure's
// FreeSolidInertia: one solids call fills both. 112 bytes: mass at 0, inertia_at_start 8, origin_at_start 80,
// solid_entry 104, 4 bytes of tail padding (no padding in the middle, so the GPU copy reads the same layout).
struct FreeSolidForViscousSolve {
  double mass = 0;                  // kg, > 0.
  Mat3 inertia_at_start{};          // kg m2, world axes, about origin_at_start; symmetric positive.
  Vec3 origin_at_start{};           // m.
  std::uint32_t solid_entry = 0;    // Its index in RatePointInputs::solids, the contact::Solid that holds its shape.
};
// The viscous push on one solid over the step: N s, and N m s about the solid's origin at the step start, world
// axes (A60). 48 bytes: push at 0, turning_push 24.
struct ViscousPushOnSolid {
  Vec3 push{};
  Vec3 turning_push{};
};
```

One source for each value: an entry with a `blocking_face_index` holds the same `face_mass` and
`velocity_before_pressure` bits as that `BlockingMaterialFace`, and every `BlockingMaterialFace` has exactly one
entry pointing at it; the joint part checks both (`kBadInput`), reading the blocking faces from
`ViscosityInputs::blocking_material_faces` (`PressureEquations` holds only their count; the list itself is private to
pressure). The slip length is a span of doubles (`RatePointInputs::
solid_slip_length`); the free solid motion out is six doubles for each solid (`ViscousCouplingArrays`).

```cpp
// viscosity_advice.h (CPU only), NEW (A57). Read by the step's planner; nothing in the solve depends on it.
// Judgments (literature-practice.md topic 1), not measured values:
inline constexpr double kNegligibleViscosityRatio = 0.1;          // Advise 0 below: total damping changes < 10 %.
inline constexpr double kSmallestVisibleWavelengthInCells = 4;    // The transfer removes the 2-cell mode (XPIC).
inline constexpr double kNegligibleViscousChange = 0.01;          // Advise 0 below: a 4-cell feature changes < 1 %.
// No unit. Physical viscosity over the transfer's own smoothing, r = 4 N / (1 - own_motion_kept),
// N = viscous_effect_per_step (ComputeViscousEffectPerStep at the smallest cell and the largest step), own_motion_kept
// of the liquid (share of its own velocity a particle keeps; 0 pure PIC). The smoothing
// nu_num = (1 - own_motion_kept) h^2 / (4 dt) is this project's derivation from the XPIC filter analysis (section 5.8),
// not a published figure; with the largest step nu_num is smallest, so r is a lower bound (the cautious side). Empty
// when own_motion_kept == 1: pure FLIP has no smoothing figure. Example: N 1e-4, own_motion_kept 0.95 gives 0.008.
// Requires: N >= 0, 0 <= own_motion_kept <= 1 (debug assertion).
std::optional<double> ComputeViscosityToSmoothingRatio(double viscous_effect_per_step, double own_motion_kept);
// No unit, 0..1. Share by which a sine feature kSmallestVisibleWavelengthInCells cells long decays over the run:
// -expm1(-kappa^2 nu T), kappa = 2 pi / (4 h), so -expm1(-pi^2 D / 4) with D = nu T / h^2, nu = viscosity / density.
// Example: 1e-3 Pa s, 1000 kg/m3, T 10 s, h 0.01 m: D 0.1, 0.2186563. The advice threshold 0.01 is D = 4.0732477e-3.
// Requires: viscosity >= 0, density > 0, run_duration >= 0, cell_width > 0 (debug assertion).
double ComputeFourCellFeatureChange(double viscosity, double density, double run_duration, double cell_width);
// No unit. Re = U L / nu, U = sqrt(2 g L) (the speed of a fall over the box's smallest extent L), nu = viscosity /
// density. Printed for information only. Example: water (1e-3 Pa s, 1000 kg/m3), L 1 m, g 9.81: 4.43e6.
// Requires: viscosity > 0, density > 0, smallest_domain_extent > 0, gravity_size >= 0 (debug assertion).
double ComputeReynoldsNumber(double viscosity, double density, double smallest_domain_extent, double gravity_size);
```

```cpp
// viscosity_capability.h
struct ViscositySceneSummary {             // Filled once by the step's capability check; flags as 5.7 defines them.
  bool has_viscous_ingredient = false;
  bool has_solid_through_cells = false;    // Fixed and driven solids off the cell face planes (5.7, decision 46).
  bool has_inclined_solid = false;         // Every free solid and every round solid sets it (5.7).
  bool has_size_change_at_surface_solid_or_viscosity_change = false;
  bool has_thin_solid_in_viscous_liquid = false;  // A plate or box thinner than a cell, liquid on both sides (5.7).
};
// Returns the first exclusion of 5.7 that the scene meets, in the order of ViscosityError.
std::expected<void, ViscosityFailure> CheckViscosityCanRun(const ViscositySceneSummary& scene);
```

```cpp
// viscosity_buffers.h
struct ViscosityBufferSettings {
  RunOn run_on = RunOn::kCpu;
  std::int64_t max_face_count = 0;           // == max_cell_count / 64 * 240 (plan decision), else kBadInput.
  std::int64_t max_cell_count = 0;           // A positive multiple of 64 (plan decision), else kBadInput.
  std::int64_t max_rate_point_count = 0;     // At most kMaxRatePointsPerCell per cell.
  std::int64_t max_coefficient_count = 0;    // At most kMaxFacesPerRatePoint per rate point.
  // 0 only: one piece. Above 0 BuildViscosityBuffers fails kSolveInBatchesNotSupported (decision 40).
  std::uint32_t max_loaded_blocks = 0;
  std::uint32_t max_sealed_gas_blobs = 0;    // NEW (A24). At least the equations' sealed_gas_blob_count; 0 without gas.
  std::uint32_t max_material_faces = 0;      // NEW (A26). At least the material face count.
  std::uint32_t max_free_solids = 0;         // NEW (A27). At least the free solid count.
  std::uint32_t max_solids = 0;              // NEW (A60). At least RatePointInputs::solids.size(), domain box included.
};
std::int64_t ComputeViscosityBufferBytes(const ViscosityBufferSettings& settings);  // Same table as the build.

class ViscosityBuffers;  // Preallocated, reused every step; lives on the CPU or the GPU. Move-only. Holds the
                         // SumBuffers and OrderBuffers every sum, order, prefix sum and grouping takes (A31), the
                         // GPU status record, and the validity mark of the rate points it holds (the geometry's
                         // step_try of the BuildRatePoints call that wrote them, 0 before and after a failure).
// kBadInput for inconsistent counts; kSolveInBatchesNotSupported for max_loaded_blocks > 0; kRunOnCallFailed when the
// processor cannot run; kOutOfMemory when a piece does not fit its RunMemory (magnitude = bytes asked). Every
// where = kRunOn entry is a piece of `run_memory`, every where = kCpu entry (the CPU copy of the push on solids) a
// piece of `cpu_run_memory`; in a CPU run the step passes the same object twice (A58). Requires: settings.run_on ==
// run_memory.run_on() and cpu_run_memory.run_on() == RunOn::kCpu (debug assertion, A30). Every other function
// requires the arrays it is given on the buffers' processor (debug assertion, A30).
std::expected<ViscosityBuffers, ViscosityFailure> BuildViscosityBuffers(const ViscosityBufferSettings& settings,
                                                                        RunMemory& run_memory,
                                                                        RunMemory& cpu_run_memory);
```

```cpp
// rate_points.h (operator part)
struct RatePointInputs {
  const grid::StaggeredGrid* grid = nullptr;
  // Cell blocks to work on; border cells are read only. BuildRatePoints accepts any range; the joint solve needs
  // every block of the grid.
  grid::CellBlockRange block_range{};
  // Same step try as the cell amounts. cell_eighths and face_piece_centres must not be null.
  const pressure::GeometrySnapshot* geometry = nullptr;
  // One entry, the liquid material set's (owner A8; all liquids are in one set). Snow, springy-solid and gas marker
  // sets are not passed (A10). Only ingredient_volume and step_try are read.
  std::span<const transfer::CellsFromParticles* const> cells_from_particles;
  std::span<const double> ingredient_viscosity;           // Pa s, by scene ingredient index. Zero for snow.
  std::span<const contact::Solid> solids;                 // Ascending solid_id. For solid velocities at points.
  // NEW (A53). m, one per `solids` entry, or empty (every solid sticks). 0 full stick; +infinity free slip; a free
  // solid's entry is 0 (free solids always stick, A27). Another size, a negative or NaN value, or a nonzero entry of a
  // free solid (a solid_entry of free_solids): kBadInput.
  std::span<const double> solid_slip_length;
  // NEW (A26). The near faces of every blocking set: velocity unknowns; the liquid sticks to them. May be empty.
  std::span<const ViscousMaterialFace> material_faces;
  // NEW (A27). One per free solid of the try, in FreeSolidPush::solid_index order. Six free motions each (decision 45).
  std::span<const FreeSolidForViscousSolve> free_solids;
  // V then Omega, 6 per free solid: the motion before pressure, read where a rate point folds a second solid into
  // rate_from_solids (5, "Stick"). The joint solve sets it to the equations' span (one source).
  std::span<const double> free_solid_motion_before_pressure;
  // kg; 0 marks a given face (5, step 5). The joint solve sets it to pressure::ComputeFaceInertia of the equations.
  const grid::FaceValues<double>* face_inertia = nullptr;
  // m/s. The array pressure::EquationInputs::velocity_before_pressure pointed to for these equations.
  const grid::FaceValues<double>* velocity_before_pressure = nullptr;
  double step_duration = 0;                               // s, positive.
};

// Builds this step's rate points into the buffers (section 5, steps 1 to 5) and sets the buffers' mark to the
// geometry's step_try. Changes nothing else. kWrongStageOrder when the geometry's mark is 0, its arrays carry
// another try, or the cell amounts carry another try; kWrongGridVersion for an input of another grid version.
std::expected<void, ViscosityFailure> BuildRatePoints(const RatePointInputs& inputs, ViscosityBuffers& buffers);

struct RatePointsSnapshot {                   // CPU copy for tests and diagnostics.
  std::vector<DeformationRatePoint> points;
  std::vector<FaceCoefficient> coefficients;  // 1/m: the stored factor sqrt(dt x point_weight) divided back out.
  std::vector<double> cell_viscosity;         // Pa s, by cell place.
};
RatePointsSnapshot ReadRatePoints(const ViscosityBuffers& buffers);
```

```cpp
// viscosity_passes.h, velocity_solve.h, viscous_push.h (operator part)
// W. Power lost for any velocity with the built rate points; zero for rigid motion. One partial per cell block in the
// grid's fixed block order, then math::TreeSum. Empty spans: material faces and free solids at their velocity
// before pressure; otherwise one value per material face and six per free solid (kBadInput).
std::expected<double, ViscosityFailure> ComputePowerLostToViscosity(
    const ViscosityBuffers& buffers, const grid::FaceValues<double>& velocity,
    std::span<const double> material_face_velocity = {}, std::span<const double> free_solid_motion = {});
struct VelocitySolveSettings {
  int max_iterations = 256;      // From viscosity.cc MacViscousVelocityBlockOptions3D.
  double tolerance = 1.0e-10;    // No unit; times the largest momentum entry, kg m/s.
};
```

The operator part's passes, inner solve and push, declared for the module's tests and called by the joint part
(2026-12-21, plan review 1). Rules common to the four: the buffers' rate-point mark is above 0 (`kWrongStageOrder`);
every `FaceValues` is bound to the grid version and block count of the rate points (`kWrongGridVersion`); every array
is on the buffers' processor (debug assertion, A30). The material face and free solid arrays are `Buffer<double>`, as
`pressure::CoupledVelocities`: null while the rate points hold no material face and no free solid, else one value per
`RatePointInputs::material_faces` entry (m/s along +axis; kg m/s for a momentum) and six per free solid (V in m/s then
Omega in rad/s; N s then N m s for a momentum); another size or a null array the rate points need is `kBadInput`. On
failure every output holds unspecified values (the joint solve writes its own outputs only at step 12).

```cpp
// viscosity_passes.h
// The point pass (step 9): for each rate point, in rate point order, the sum over its stored coefficients in face
// order of stored coefficient x velocity, then its material face term and its free solid term (stored R x xi):
// sqrt(dt W) E x, without g, into the buffers' point rates (m kg^(1/2) / s). One item per rate point, no sum across
// items. Fails: kBadInput, kWrongStageOrder, kWrongGridVersion, kNotFinite (cell_index the rate point's cell),
// kRunOnCallFailed.
std::expected<void, ViscosityFailure> ComputeScaledPointRates(
    ViscosityBuffers& buffers, const grid::FaceValues<double>& velocity,
    const Buffer<double>* material_face_velocity, const Buffer<double>* free_solid_motion);
// One operator use K x = M x + dt E^T W E x: the point pass, then the face pass, a gather per destination. Per solved
// face: face_inertia x u plus the sum over its rate points (the list by face, rate point order) of stored coefficient
// x point rate; 0 at a given face. Per material face: face_mass x w plus its terms. Per free solid: its 6 x 6 mass
// block times xi plus the sum of stored R^T x point rate, by the per-group rule. Fails: as ComputeScaledPointRates.
std::expected<void, ViscosityFailure> ComputeMomentumFromVelocity(
    ViscosityBuffers& buffers, const grid::FaceValues<double>& velocity,
    const Buffer<double>* material_face_velocity, const Buffer<double>* free_solid_motion,
    grid::FaceValues<double>& momentum, Buffer<double>* material_face_momentum, Buffer<double>* free_solid_momentum);

// velocity_solve.h
struct VelocitySolveReport {
  int iteration_count = 0;
  double largest_momentum_error = 0;  // kg m/s: the true error of the accepted x, from the operator.
};
// Step 9: solves K x = momentum by conjugate gradients with the scaling of step 6 (the velocity diagonal at each solved
// face and material face, each free solid's 6 x 6 block factored exactly), from x = 0. Every dot: one partial per cell
// block, then math::TreeSum over the blocks; the material face part, then the free solid part, each by math::TreeSum,
// added once in that order. Stops as step 9. Writes x at every solved face, material face and free solid; a given face
// keeps its bytes. Fails: kBadInput, kWrongStageOrder, kWrongGridVersion, kNotFinite (also a curvature that is not
// positive: magnitude the curvature), kVelocitySolveDidNotConverge (magnitude the largest error, limit the tolerance
// times the largest momentum entry), kRunOnCallFailed.
std::expected<VelocitySolveReport, ViscosityFailure> SolveVelocity(
    ViscosityBuffers& buffers, const VelocitySolveSettings& settings, const grid::FaceValues<double>& momentum,
    const Buffer<double>* material_face_momentum, const Buffer<double>* free_solid_momentum,
    grid::FaceValues<double>& velocity, Buffer<double>* material_face_velocity, Buffer<double>* free_solid_motion);

// viscous_push.h
// A60: per solid of RatePointInputs::solids, minus the sum over the rate points whose stored solid index is that solid
// of the stored R entries times the point rate with g (sqrt(dt W) (E x + g)): one partial per cell block (its rate
// points in order), then math::TreeSum over the partials in block order. One entry per solid, in that order (another
// size: kBadInput); 0 for a solid no rate point reads. Fails: as ComputeScaledPointRates.
std::expected<void, ViscosityFailure> ComputeViscousPushOnSolids(
    ViscosityBuffers& buffers, const grid::FaceValues<double>& velocity,
    const Buffer<double>* material_face_velocity, const Buffer<double>* free_solid_motion,
    Buffer<ViscousPushOnSolid>& push_on_solids);
```

```cpp
// solve_viscosity_and_pressure.h (joint part)
struct ViscositySettings {                 // Hashed with the scene; holds no cancel flag.
  VelocitySolveSettings velocity_solve{};  // The inner solve: 256 iterations, 1e-10.
  int max_pressure_iterations = 256;       // From mac_viscous_pressure_3d.cc:49.
  int kept_response_count = 32;            // From kCoupledPressureRestartLength3D.
  // The acceptance limits of the pressure module; only max_volume_error_rate and jump_error_fraction are read.
  pressure::SolveSettings pressure_acceptance{};
};

struct ViscosityInputs {
  // The liquid inputs. Their face_inertia and free_solid_motion_before_pressure stay empty (kBadInput otherwise): the
  // solve fills them from the equations.
  RatePointInputs rate_point_inputs{};
  // Same step try as the geometry; may hold blocking-material faces, sealed gas blobs and free solid pushes.
  const pressure::PressureEquations* pressure_equations = nullptr;
  // The buffers that built pressure_equations (the check, the zero mean and the offset take PressureBuffers&).
  pressure::PressureBuffers* pressure_buffers = nullptr;
  // CPU memory on either processor: the span given to pressure::EquationInputs::blocking_material_faces for these
  // equations, read by the one-source checks (section 3, viscous_solid_types.h). A size other than the equations'
  // blocking_material_face_count: kBadInput.
  std::span<const pressure::BlockingMaterialFace> blocking_material_faces;
};

// What pressure::SolvedArrays lacks. Written with it, before its mark is set; the mark covers both (decision 39).
struct ViscousCouplingArrays {
  std::span<double> material_face_velocity_after_solve{};  // m/s along +axis, one per material face.
  std::span<double> free_solid_motion{};  // V (m/s) then Omega (rad/s), 6 per free solid: pressure::
                                          // CoupledVelocities::free_solid_motion's layout.
};

struct ViscosityResult {
  pressure::FlowImbalanceReport flow_imbalance;  // From the accepted velocity, as SolvePressure reports it.
  int pressure_iteration_count = 0;              // Outer iterations.
  int velocity_solve_count = 0;
  int velocity_iteration_count = 0;              // Summed over all inner solves.
  double largest_momentum_error = 0;             // kg m/s, true error of the accepted velocity.
  double power_lost_to_viscosity = 0;            // W, as ComputePowerLostToViscosity at the accepted velocity.
  // NEW (A60). -dt R^T E_s^T W (E x + g) at the accepted velocity, one per rate_point_inputs.solids entry in that
  // order, every motion kind; 0 for a solid no rate point reads. Per solid: one partial per cell block, then
  // math::TreeSum over the partials in block order. A span over a CPU array the buffers own, valid until the next
  // call on these buffers; written only on success.
  std::span<const ViscousPushOnSolid> viscous_push_on_solids;
};

// Stage 11 (owner A5, A6). Finds the face velocity and the cell pressure together, in one solve, for a scene with a
// viscous ingredient: builds the rate points, then solves (face mass + step_duration x drag) velocity = momentum
// inside an outer loop on the pressure until pressure::CheckFlowImbalance accepts (section 5, steps 1 to 12). The
// step calls it in place of pressure::SolvePressure, which is not called in such a scene.
// Inputs: rate_point_inputs.block_range covers every block of the grid. `cancel_requested` may be null; it is read
// before each inner solve.
// Outputs (decision 39): outputs.pressure (Pa, 0 in a cell without an equation) and outputs.velocity_after_pressure
// (m/s, every face piece; a given face takes its velocity before pressure), both non-null, bound to the equations'
// grid version and distinct from every input; outputs.blocking_material_velocity_after_pressure, entry k the solved
// velocity of the material face whose blocking_face_index is k (A26; not SolvePressure's elimination formula);
// outputs.sealed_gas_pressure, the accepted blob unknowns; and `extra`. Span sizes as the equations' and the
// inputs' counts (kBadInput). outputs.step_try is 0 from the start of the call; on success every array is written,
// then step_try = the equations' step_try. On any failure, kCancelled included, every array keeps its bytes and the
// mark stays 0 (after kRunOnCallFailed from a failed GPU call the arrays are unspecified).
// Fails: kBadInput, kWrongGridVersion, kWrongStageOrder (the geometry, the cell amounts and the equations do not
// carry one step try, or the equations are not the build their buffers hold), the build's errors, kNotFinite,
// kVelocitySolveDidNotConverge, kPressureSolveDidNotConverge, kCancelled, kRunOnCallFailed, kInternalFault,
// kOutOfMemory (GPU, see the enum); a pressure failure as ToViscosityFailure maps it.
std::expected<ViscosityResult, ViscosityFailure> SolveViscosityAndPressure(
    const ViscosityInputs& inputs, const ViscositySettings& settings,
    const std::atomic<bool>* cancel_requested, ViscosityBuffers& buffers,
    pressure::SolvedArrays& outputs, ViscousCouplingArrays extra = {});
```

```cpp
// viscosity_error_message.h
std::string_view ToMessage(ViscosityError error);
// Stable code: the enumerator's name without the k, lower snake case ("solve_in_batches_not_supported").
std::string_view ToName(ViscosityError error);
```

`BuildViscosityMemoryEstimate(settings)` (`viscosity_memory_estimate.h`) returns one entry per array (A58: each
array is its own 256-byte-aligned piece of a `RunMemory`; an entry's copies equal the number of arrays of that
element size it stands for); `ComputeViscosityBufferBytes` is their sum (`base/memory_count.h`). Entries, all `kRunOn`
unless named: cell viscosity and the cell vectors (pressure trial, imbalance, pressure diagonal, 2 x 32 kept
directions and responses); rate points (40 B) and their coefficients by point and the list by face (16 B each);
`first_use_of_face`; rate point rates; the eight face vectors; "viscosity: sealed gas blob vectors" (70 x 8 B per
blob, A24); "viscosity: material face vectors" (12 x 8 + 16 B per material face, A26); "viscosity: free solid vectors
and blocks" ((12 x 6 + 2 x 36) x 8 B per free solid, A27); "viscosity: solid point coefficients" (52 B beside every
rate point: solid index and the six coefficients `R`, A60); "viscosity: solid viscous push partials" (48 x
`max_solids` B per cell block, A60); "viscosity: viscous push on solids" (48 x `max_solids` B, once `kRunOn` and once
`kCpu`); the status record; the `SumBuffers` and `OrderBuffers`; and one `MemoryWhere::kDriverStack` entry on the GPU,
as pressure's: `kViscosityStackBytes` of the private `viscosity_stack_gpu.h`, the `std::max` of the `k<Op>StackBytes`
that each viscosity GPU header states (the largest local memory per thread of its file's functions, measured by ptxas,
pinned by that file's GPU test), reserved by `ReserveViscosityStackOnGpu`, with `ComputeViscosityResidentThreadsOnGpu`,
the CPU test `ViscosityStack, EntryIsAtLeastTheFrameOfEveryGpuFile` and the GPU test
`ViscosityStack, EveryFunctionFrame_AtMostTheEntry` (`pressure/pressure_stack_gpu.h` is the pattern). A rate point
thread holds a `grid::NearbyFaceList` (888 bytes) and reads its fit positions through it (`ComputeFittedChangeFrom`),
so no array of positions sits on its frame; pressure's largest frame is 2,960 bytes.

## 4. Consumes from other modules

Each item is marked EXISTS (Foundation, including the `base/` additions) or PROVIDED (by a designed module,
with the name as that module's section 3 has it).

Foundation (EXISTS): `Vec3`, `Mat3`, `math::Dot`, `math::Cross`, `Axis`, `kUp`, `RunOn`, `CheckCanRunOn`,
`FLUIDITY_CPU_AND_GPU`, `cpu_only.h`, `std::atomic<bool>` for the cancel input.

Foundation `base/` additions (EXISTS, `shared-interface.md` section (a)). This design first wrote
`ComputeFixedTreeSum`, `ComputeFixedTreeDot`, `ComputeFixedTreeLargest` and `GroupByDestination`:

A15: every dot product and `power_lost_to_viscosity` is block partials then `math::TreeSum` (decision 9);
`ComputeTreeDot` over a whole buffer is no longer used for the solve's dots. `ComputeLargestMagnitude` stays
(exact in any order). Foundation as built also gives `MemoryEstimateEntry::where` (`MemoryWhere { kRunOn, kCpu }`),
`ComputeExclusivePrefixSum` taking `OrderBuffers` (one form, A31); buffers on one processor are a precondition, so
no processor mismatch is mapped (A30) (EXISTS, `plan-decisions.md`). NEW (A58; Foundation Tasks 17 to 19,
`base/run_memory.h`): `RunMemory`, `BuildBuffer(RunOn, size, RunMemory&)`, `BufferError::kRunMemoryTooSmall`
(mapped to `kOutOfMemory`), the `RunMemory&` forms of `BuildSumBuffers` and `BuildOrderBuffers`,
`ComputeRunMemoryBytes(estimate, counts, where)` (EXISTS).

```cpp
namespace fluidity {
// base/tree_sum.h (shared). Block partials of power_lost_to_viscosity and of every dot are summed with it.
namespace math { FLUIDITY_CPU_AND_GPU double TreeSum(const double* values, std::size_t count); }
// base/ordered_sums.h. Sums over a fixed binary tree on the indexes; same bytes on every run on one processor.
std::expected<double, BufferError> ComputeTreeSum(const Buffer<double>& values, std::size_t count);
std::expected<double, BufferError> ComputeTreeDot(const Buffer<double>& first, const Buffer<double>& second,
                                                  std::size_t count);
std::expected<double, BufferError> ComputeLargestMagnitude(const Buffer<double>& values, std::size_t count);
// base/stable_order.h. Groups items by destination and keeps item order inside a group.
std::expected<void, BufferError> BuildGroupsByDestination(
    const Buffer<std::uint32_t>& destination, std::size_t item_count, std::uint32_t destination_count,
    Buffer<std::uint32_t>& first_of_group, Buffer<std::uint32_t>& item_order);
template <typename Value> class Buffer; struct MemoryEstimateEntry;
namespace math { double Sqrt(double); double Abs(double); bool IsFinite(double); }
}
```

A `grid::FaceValues<double>` or `CellValues<double>` is passed to the sums through its `buffer()`.

Grid (PROVIDED by grid 3.1 to 3.7). What this design first wrote, and the grid's declaration that serves it:

| First written here | Provided by grid |
|---|---|
| `MixedSizeGrid` | `grid::StaggeredGrid`; `tables(run_on)` gives `grid::GridTables` for the shared formulas |
| `CellBlockRange` with `std::int32_t` fields | `grid::CellBlockRange { std::uint32_t first_block; std::uint32_t block_count; }` |
| `FaceField`, `CellField` | `grid::FaceValues<double>`, `grid::CellValues<double>` |
| `cell_id` (`std::int64_t`), `face_index` (`std::int32_t`), `-1` for none | `grid::CellId`, `grid::FacePlaceIndex`, `grid::kNoIndex`; cells in arrays are `grid::CellPlaceIndex` |
| `FacePiece`, `ReadFacePiece` | `ToAxis(face)`, `FindCellLow`, `FindCellHigh`, `ComputeFacePosition`, `ComputeFaceArea` |
| `FindFacePiecesOfCell(grid, cell, axis, side, out)` | `FindFacePieces(tables, cell)` (up to 24, ascending index); keep those with `ToAxis(face) == axis` whose `FindCellLow` or `FindCellHigh` is the cell |
| `CellsAroundEdge { cell[4]; same_size; }`, `FindCellsAroundEdge` | `grid::CellsAroundEdge { cells[4]; is_same_size; }`, `FindCellsAroundEdge(tables, cell, first_axis, second_axis, quarter)` (grid 3.7) |
| `FindNearbyFaces(grid, cell, axis, reach, out, max)` | `grid::FindNearbyFaces(tables, ComputeCellCenter(tables, cell), axis, ToCellBlockIndex(cell), &error)`. `kFitReach` equals `grid::kWeightCurveReach` (1.5); window `-1.5 h < x <= 1.5 h`, size levels one up and one down; at most `grid::kMaxNearbyFaces` (216) faces in a `NearbyFaceList` of 888 bytes |
| fixed block order for the power-lost partials | the grid's fixed block order of `CellBlockIndex` |


Pressure (EXISTS, `src/fluidity/pressure/`, design 05 section 12; pressure has no hook into this solve, owner A5).
The column "Part" says which part of this module may include it (decision 34). What this design first wrote, and
pressure's declaration:

| First written here | Provided by pressure | Part |
|---|---|---|
| per face piece `open_area` | `FacePieceGeometry::open_area` | operator |
| per face piece `solid_flux` | `FacePieceGeometry::solid_volume_rate` (the same value the flow imbalance adds, pressure ledger Ruling 47) | operator |
| per face piece `solid_normal_velocity` | not needed: `solid_volume_rate` already holds blocked area times that speed | - |
| per cell `open_volume` | `CellGeometry::open_volume` | operator |
| per cell `liquid_volume` | `CellGeometry::filled_volume` | operator |
| per cell `liquid_volume_in_cell_eighth[8]` | `CellEighthGeometry::filled_volume_in_cell_eighth`, through `GeometrySnapshot::cell_eighths` (C3) | operator |
| per cell `liquid_covered_solid_centre` | `CellEighthGeometry::liquid_covered_solid_centre` and `liquid_covered_area` (C3) | operator |
| per face piece `liquid_covered_open_centre` | `FacePieceCentre::liquid_covered_open_centre`, through `GeometrySnapshot::face_piece_centres` (C3) | operator |
| the validity mark of the geometry | `GeometrySnapshot::step_try`, `arrays_step_try` | operator |
| `face_mass` (0 = given) | `pressure::ComputeFaceInertia(equations, face_inertia)`; 0 on a face piece with no connection | joint |
| `surface_pressure_push` | the given part of `ComputePressurePush(equations, pressure, GivenTerms::kIncluded, push)`: reference pressures, surface tension, jumps | joint |
| `ApplyPressurePush(equations, pressure, momentum)` | `ComputePressurePush(equations, pressure, given_terms, push)`; push is in N s = kg m/s | joint |
| `GivenFlows { kIncluded, kLeftOut }` | `pressure::GivenTerms { kIncluded, kLeftOut }` | joint |
| `ComputeFlowImbalance(equations, pressure, velocity, given_flows, out)` | `pressure::ComputeVolumeError(equations, pressure, velocity, given_terms, volume_error)` | joint |
| `ComputeScaledPressureDiagonal` | `pressure::ComputeOwnWeight(equations, &connection_scale, own_weight)` | joint |
| `ApplyStartPressure` | `pressure::ComputeStartPressure(equations, pressure)` (the carried pressure) | joint |
| `in_equations` per cell | `pressure::ComputeWasSolved` (`cell_was_solved`) | joint |
| `is_pinned` | none: pressure pins no cell. `ApplyZeroMeanToSealedBlobs` for a direction, `ApplyPressureOffset` for the result | joint |
| `StopRule`, `ComputeStopRule` | `pressure::CheckFlowImbalance(equations, pressure, velocity, settings, buffers)` with `pressure::SolveSettings` | joint |
| `PressureResult` | `pressure::FlowImbalanceReport` | joint |
| the outputs and their mark | `pressure::SolvedArrays` (written, decision 39) | joint |
| the validity marks of the equations | `PressureEquations::step_try`, `build_number` | joint |
| `PressureFailure` | the 19 values of `pressure_error.h`, mapped by `ToViscosityFailure` | joint |
| the stretch-point invariant | `pressure::ComputeFlowImbalance(equations, velocity, flow_imbalance)` | tests |
| batch cut, loaded piece, copies (A15) | `pressure::SolveBatches` and its copies: not used (decision 40) | none |
| "accepted" | `CheckFlowImbalance` returns a report; `PressureError::kNotConverged` means "not yet" (plan decision) | joint |

A24 (pressure, `plan-decisions.md` A24 section): no piece rejects coupled equations. This module calls the forms
with a sealed-gas `Buffer<double>`: `ComputePressurePush(equations, pressure, sealed_gas_pressure, given_terms,
push)`, `ComputeVolumeError(..., sealed_gas_pressure, velocity, given_terms, volume_error,
sealed_gas_volume_error)`, `ComputeOwnWeight(..., own_weight, sealed_gas_own_weight)`,
`ComputeStartPressure(..., pressure, sealed_gas_pressure)` and the `CheckFlowImbalance` form with the blob pressures
given (EXISTS). A26, A27: `CoupledVelocities`, the `ComputeVolumeError` and `CheckFlowImbalance` forms with it,
`ComputeCoupledPush`, the `ComputeOwnWeight` form with `material_face_scale`, and the `FreeSolidPush` entries
(EXISTS, built for this solve; no caller before it). `ComputeBlockingMaterialVelocities` (the A24 elimination) is
not called: a material face is a solved unknown here (A26).

The ladder: the joint solve builds no pressure ladder. Its outer direction is the diagonal of step 11 (decision 36).
Design 05's sentence that the joint solve uses the ladder built with a `connection_scale` (05:1699-1700) does not hold
until the counts measured here choose another direction; P43-m2 (only rung 0 is checked for a zero diagonal under a
scale) stays parked with no caller.

Transfer (EXISTS, transfer 3): `transfer::CellsFromParticles::ingredient_volume` (indexed `cell place x
ingredient_count + ingredient`: the volume fraction times the current volume; the fraction is `ingredient_volume /
current_volume`, and a cell with `current_volume == 0` holds no liquid and gets no viscosity) and its `step_try`; the
`CellsFromParticles` of the one liquid material set (owner A8). Transfer reads nothing from this module; it records
`kFromSolve` for faces this solve wrote. It reads the solved face array and `was_solved`, not `pressure::SolvedArrays`.
Contact (EXISTS, contact 3.2): `contact::Solid` (boxes, planes, `kSphere`, `kCylinder`; A74),
`SolidVelocitySample` (DECIDED name) and `ComputeSolidVelocitySample(solids, solid_count, elapsed, point,
search_distance)`.
Materials (PROVIDED by materials 3, built later): `ingredient_viscosity()`, Pa s by scene ingredient index (zero for
snow, springy solids and gas): a `std::span<const double>`, as `RatePointInputs::ingredient_viscosity` takes it.
Solids (PROVIDED by solids 3, built later; turned round on 2026-12-21, decision 38): solids includes
`viscosity/viscous_solid_types.h` and converts into its records (`ToViscousMaterialFaces`,
`ToFreeSolidsForViscousSolve`); it passes `SolidsTry::slip_length()` as `solid_slip_length`, takes
`ViscousCouplingArrays::material_face_velocity_after_solve` (`ApplyViscousSolveToMaterials`), its `free_solid_motion`
(`ApplySolvedMotionToSolids`) and `ViscosityResult::viscous_push_on_solids` (`ApplyViscousPushes`). Viscosity
includes nothing of solids. `solids::SolidsSummary` gives the step the fields of `ViscositySceneSummary`, with the
flags as 5.7 defines them. Guides (A59) come with the solids group, which adds them to pressure and viscosity together.
Step (PROVIDED by step 3, built later): fills `ViscositySceneSummary` and calls `CheckViscosityCanRun`; runs stage 11
`SolveViscosityAndPressure` when any ingredient has viscosity, else stage 12 `SolvePressure` (owner A6; A25: "has
viscosity" means a viscosity setting above 0, fixed for the run); passes the cancel flag; passes the same step-owned
`pressure::SolvedArrays` to either solve, and `ViscousCouplingArrays` to this one; sets `pressure_buffers`; builds
`ViscosityBuffers` with `max_loaded_blocks = 0` (a viscous scene too big for one piece fails
`kSolveInBatchesNotSupported`), `max_sealed_gas_blobs` = gas's `max_gas_blobs`, `max_solids` and the two `RunMemory`
objects (A58); rejects a guided free solid in a viscous scene until the solids group adds guides; prints
`ComputeViscousEffectPerStep` and the advice of `viscosity_advice.h` per liquid from its planner (A25, A57).
Cell resize and batches (PROVIDED by the cell resize and batches design, built later): no grid-only region (A64);
`SolvePlace::kInPieces` is not offered to a viscous scene while the batched layout is deferred (decision 40).

## 5. Method

Ported unchanged unless a step says FIXED or NEW. Symbols appear only here and in the paper.

Equations (papers: variational Stokes, backward Euler). With face velocities `u`, face mass `M`, rate point
coefficients `E`, rate point weights `W`, solid part `g = rate_from_solids`, flow-imbalance operator `D`, squeeze
allowance `C`, pressure `p`, step duration `dt`:

```text
(M + dt E^T W E) u = M u_before + dt A (p_low - p_high) + dt A push - dt E^T W g
D u + C (p - p_previous) = given flows
```

`W = 2 mu V` for a stretch point and `4 mu V` for a shear point (the shear entry appears twice in the
tensor). Power lost is `sum W (E u + g)^2`, never negative.

**Build (steps 1 to 5).**

Steps 1 to 5 are the operator part (`BuildRatePoints`); steps 6 to 12 the joint part, which calls the operator part
for every pass and solve (decision 34).

1. Cell viscosity. For each cell in the range with `filled_volume > 0`: `ComputeMixtureViscosity` over its
   ingredient fractions `ingredient_volume / current_volume` (from the one liquid material set; a cell with
   `current_volume == 0` holds no particle liquid). A cell with liquid but zero
   ingredient volume takes the value of the touching cell with volume and the lowest `CellId`; if none, zero.
   FIXED: moved here from the pressure-law code; the "nearest same-liquid" search becomes this one-ring rule.
2. Stretch points. One per axis for each cell of the range with `filled_volume > 0`, read from the geometry, so the
   operator part needs no equations (decision 35). A surface cell whose centre lies in air but that holds liquid
   below it is `kAir`, with `filled_volume > 0` and no equation (`pressure/liquid_surface_steps.h:249-256`); it keeps
   its stretch points, so the liquid in it keeps its drag (as `main`'s wet volume does), and no part checks stretch
   points against equations (revised 2026-12-21, plan review 1 C1). Coefficient of each of its face pieces (up to
   four per side): `sign x open_area / open_volume`, sign `+` on the high side. Blocked area adds
   `sign x solid_volume_rate / open_volume` to `rate_from_solids`, with `solid_volume_rate` the very
   `FacePieceGeometry` value the flow imbalance adds (pressure ledger Ruling 47), so a still liquid beside a moving
   solid shows no stretch that pressure does not see. Weight `2 x viscosity x filled_volume`. Invariant, with its
   sign, in every cell with an equation: `pressure::ComputeFlowImbalance` is inflow minus outflow, so
   `flow_imbalance[c] == -open_volume[c] x (sum of the three stretch rates of c, rate_from_solids included)`, with no
   squeeze term (`ComputeFlowImbalance` writes 0 in a cell without an equation, `pressure/flow_imbalance.h:165`).
   FIXED: the same-size path used `1/h` and a separate domain box correction; this one rule gives `1/h` on a full
   cell. NEW: the divisor is the open volume, so a cell cut by the liquid surface keeps
   the exact derivative (decision 5).
3. Shear points. For each cell, each axis pair (XY, XZ, YZ) and each of the four edges of that pair, take the
   cell's liquid quarter at that edge (two cell eighths) and `FindCellsAroundEdge`:
   - **Crossed by a solid** (decision 46): a cell whose open volume share `open_volume / cell_volume`, or the open
     area share of one of its face pieces, lies strictly between `kSolidPlaneTolerance` and `1 -
     kSolidPlaneTolerance`. The test reads pressure's geometry only, so viscosity and pressure see one set of solids.
     An inclined or round solid crosses the cells it passes through, and so does an axis-aligned plane off the cell
     face planes; a plane on the face planes (within `kSolidPlaneTolerance x h`) crosses none.
   - **Edge point** when the cells around the edge all have one size and no cell at the edge is crossed by a solid.
     Built once, by the touching cell with the lowest `CellId` (FIXED: was the first present cell in `(z, y, x)`
     order). Weight `ComputeShearWeight` over the four liquid quarters. Zero weight: no rate point. Otherwise check
     the wet quarters connect through open faces, then for each of the two derivatives take the nominal face pair
     with coefficient `-/+ 0.5 / cell_width`. Each face of the pair is read or missing (rule M); a missing face is
     replaced by rule (a), a solid on the face plane, or rule (b), the liquid surface beyond: the nearest face pair
     that shares an open connection with the edge, smallest squared offset first, ties by lower `FacePlaceIndex`,
     both of its faces read.
   - **Rule M** (decision 46). A face piece is *closed* when its open area is at most `kSolidPlaneTolerance` times its
     area. A face of the pair is **read** when it is solved (face inertia above 0, not closed) or is a
     *solid-flow face*: closed, ends `kLiquidToSolid`, its centre within `kSolidPlaneTolerance x h` of the surface of a
     fixed solid, a driven solid or the domain box. A solid-flow face is given at its solid flow (step 5). A face is **missing** by the
     first of these tests that holds, in this order, the read test standing between (m3) and (m4):
     - (m1) it has no face place (beyond the grid);
     - (m2) it is a near material face (its place is a `material_faces` entry);
     - (m3) its centre lies in or on a free solid (`ComputeDistanceToSolid` at most `kSolidPlaneTolerance x h`);
     - (m4) it is not read: closed or of face inertia 0, and not a solid-flow face (in air, with no liquid at either
       end, or inside a fixed or driven solid).
     One face missing: (m2) takes the material stick at `h / 2` ("Stick" below); (m1), (m3) and (m4) take rule (a),
     then rule (b). Both faces missing: rule (b).
   - **Rule (a)**, with `P` the read face, `F` the missing face, `h` the nominal pair distance (the cell width) and
     `Q = (P + F) / 2`, the point of the face plane between them. No cell at the edge is crossed by a solid, so a
     solid the pair meets has a face on that plane. The candidates are the faces of the solids of `inputs.solids`
     whose own axes are the world axes up to quarter turns (boxes, free boxes included; flat solids; plates; the
     domain box's closed sides; the two flat ends of a `kCylinder` whose axis is a world axis), picked by world
     normal. A face counts when it is perpendicular to the pair axis, its out-of-solid normal points from `F` toward
     `P`, its plane lies within `kSolidPlaneTolerance x h` of `Q`, and `Q` lies within its extent on the two other axes
     (a cylinder end: within `radius + kSolidPlaneTolerance x h` of the axis), each extent widened by
     `kSolidPlaneTolerance x h` (a box edge on the edge line counts; round-off loses no face). The round side of a
     cylinder is no candidate: a cell beside it is crossed and takes fitted points. The lower solid index wins a tie. Rule (a) builds these planes from each
     solid's pose and `half_size` itself: contact's `ToFacePlane` covers domain sides and plate sides only, and a
     box's planes are local to contact's sweep code. No face counts: rule (b).
     - `d = h / 2`, always. The coefficient on `P` is `-/+ 0.5 / sqrt(d (d + lambda))` ("Slip length"; `1 / h` at
       slip length 0), and the solid's velocity at `Q` times the opposite coefficient goes to `rate_from_solids`; a
       free solid's velocity at `Q` is `R xi` ("Stick").
     - `main` has no rule to port here: its production edge path (`main:viscosity.cc:965-1194`) adds no shear entry
       at a solid, and its test-only wall entry (`main:viscosity.cc:1290-1327`) takes the wall, its axis and its side
       from the caller (`main:native/tests/mac_viscous_traction_cases.h:245-260`) at the fixed distance `h / 2`
       (coefficient `-/+ 1 / h`), with no search and no slip length. Rule (a) gives `main`'s entry wherever `main`'s
       callers put a solid (on the face plane between `P` and `F`).
     - Rejected (decision 46): the nearest or deepest solid seen from `P`, `Q` or `F` (ties with a closed domain side
       at channel corners and x ends keep the domain box, reviews 3 and 4; a box edge or two overlapping solids give
       another solid than the one the pair meets, review 5); a distance from `ComputeDistanceToSolid` with a lower
       bound for solid planes off the cell planes (five reviews did not close it; the exact rule there is later work, Open).
     FIXED: (a) is the test-only half-cell matrix row made the production rule, so viscous liquid always sticks to
     solids, on every path and with no setting (decision 3).
   - **Fitted point** otherwise (a size change at the edge, or a cell at the edge crossed by a solid: inclined,
     round, or axis-aligned off the cell face planes). The cell's liquid quarter joins that cell's fitted point for
     the axis pair; weight `4 x viscosity x (sum of joined quarters)`. Positions are `liquid_covered_open_centre` of
     the faces `grid::FindNearbyFaces` lists at the cell centre (its whole rule in section 3, `fitted_change.h`) that
     rule M reads (solved faces and solid-flow faces, a solid-flow face at its solid flow; a missing face never
     enters), and at most one solid point (known velocity), read through the list by index (`ComputeFittedChangeFrom`).
     `ComputeFittedChange` gives both derivatives; the rate point is half their sum. Known velocities go to
     `rate_from_solids`. A cell crossed by an axis-aligned fixed or driven solid off the cell planes gets its stick
     here, from the solid point: first order, and closed to users by `has_solid_through_cells` until the lift of 5.7
     passes (decision 46). The solid point (decision 46):
     - Its solid is the nearest solid of finite slip length seen from the cell's `liquid_covered_solid_centre` `c`
       (`ComputeDistanceToSolid` over those solids, smallest distance first, the lower solid index on a tie), within one
       cell width of `c`; only a cell with `liquid_covered_area > 0` looks (with none, `c` is the cell's own centre,
       `pressure/liquid_surface_steps.h:423`). None found (no covered solid, or only solids of slip length +infinity
       near): no solid point and no stick term; the fit uses faces only, as rule (a) reads nothing from such a solid.
     - The point is that solid's surface point `c - distance x normal_out_of_solid`, moved `lambda` farther into the
       solid (`- lambda x normal_out_of_solid`, see "Slip length"); its velocity the solid's at the surface point.
       It sorts among the candidates by its surface point (`NearbyFacePosition::sort_key`), and the fit and its
       independence tests read the moved point. Sorted by the moved point it falls behind the faces once `lambda`
       passes about `0.6 h`, and a fitted solid point then slides freely (wall-rules investigation, H5).
     - Why not `c` itself: `c` is the centre of all solid surface the liquid touches in the cell
       (`pressure/liquid_surface_steps.h:421-460`), so in an edge or corner cell it lies off every solid (in a big
       cell touching a plate and two closed sides, 1/6 m from all three).
     - `main` has no rule to port here: its fit (`main:liquid_adaptive_step_3d.cc:279-302`) adds, per face piece, the
       centre of the piece's wet blocked area (`main:graded_liquid_boundary_geometry_3d.cc:278-341`, a point on the
       face plane inside the solid) at the scene's one wall velocity (`main:liquid_adaptive_step_3d.cc:200-215`); a
       scene there has one solid (`main:liquid_adaptive_step_3d.cc:449-456`) and no slip length. The rebuild's geometry
       holds one covered centre per cell, not per face piece (`pressure/viscosity_geometry.h:29`).
     NEW: the split by edge. On `main` a
     mixed-size grid used fitted points for every cell and a same-size grid used edge points for every
     edge; each rule is kept where it was proven and the liquid quarters still cover every cell exactly once.
4. Order (decision 9). Rate points are ordered by the cell's block index, then ascending `CellId`, then kind, then
   axis pair (XY, XZ, YZ), then quarter (0..3), and kept grouped by block (begin offset per block); built as count per
   cell, exclusive prefix sum, write. Coefficients inside a rate point by `FacePlaceIndex`. A second list holds, for
   each face, its `(rate point index, coefficient)` pairs by rate point index (`BuildGroupsByDestination`). Each stored
   coefficient is `sqrt(dt x point_weight) x coefficient`, so the operator and its diagonal use the same numbers and the
   operator is symmetric by construction.
5. Check. One finite check over weights, coefficients and `rate_from_solids`. Given faces are not solved: their
   velocity times their coefficient moves into `rate_from_solids`, and their stored coefficient becomes zero. In a
   shear point the given faces are the solid-flow faces of rule M (step 3), read at their solid flow
   `solid_volume_rate / area`, pressure's one source for the velocity of a closed face (in a run transfer writes another value into
   `velocity_before_pressure` there; review 5, M1). In a stretch point a face piece with `face_inertia == 0` is given
   at `velocity_before_pressure` (the air faces of a `kAir` surface cell; a closed piece has coefficient 0).

**Solve (steps 6 to 12).**

6. Diagonals. `velocity_diagonal = face_inertia + sum of squared stored coefficients`. The pressure diagonal is
   `pressure::ComputeOwnWeight` with `connection_scale = face_inertia / velocity_diagonal`: thick liquid moves
   less for the same pressure difference (`mac_viscous_pressure_3d.cc:208-230`). It is the only use of a
   `connection_scale`; no ladder is built (decision 36).
7. Base momentum per solved face: `face_inertia x velocity_before_pressure`, plus the given part of the
   pressure push (`pressure::ComputePressurePush` at zero pressure with `GivenTerms::kIncluded`: reference
   pressures at air ends, surface tension, jumps), `- sum over its rate points of stored coefficient x
   sqrt(dt x W) x rate_from_solids`.
8. Start pressure from `pressure::ComputeStartPressure`. CHANGED: `main` first solved once at zero pressure to
   measure the start imbalance for its start-total limit; with that limit dropped (step 10) the extra solve is
   not made.
9. Velocity solve for a trial pressure (inner loop, conjugate gradients with diagonal scaling):
   momentum = base (left out for a search direction) plus `pressure::ComputePressurePush` with
   `GivenTerms::kLeftOut`. One operator use is two passes:
   point pass `rate[s] = sum over its coefficients, in face order`; face pass `out[f] = face_inertia x u[f] +
   sum over its rate points, in rate point order, of coefficient x rate[s]`. Every dot product is one partial per cell
   block then `math::TreeSum` over the blocks in block order (decision 9). Stop when the largest error is at most
   `velocity_tolerance x largest momentum entry`; then recompute the true error from the operator and accept
   only if it also passes, else continue with a fresh direction. Fails: non-positive curvature, non-finite
   value, iterations used up.
10. Measure `pressure::ComputeVolumeError(..., GivenTerms::kIncluded)`. Accept by the pressure module's rule
    (`pressure::CheckFlowImbalance` with `ViscositySettings::pressure_acceptance`), the same rule for both
    solves: one limit, `max_volume_error_rate` per cell (`2e-5 1/s` over its `filled_volume`), plus
    `jump_error_fraction` where a jump is present. `main`'s second limit (`2e-6 m3/s + 2e-6 x` the start
    total) is dropped (`owner-questions.md` Q27, recommended option).
11. Otherwise correct the pressure: direction = imbalance / pressure diagonal (the diagonal direction of the proof of
    concept, decision 36; every scene prints the outer and inner counts, on which a better direction is chosen later;
    then
    `pressure::ApplyZeroMeanToSealedBlobs`; pressure pins no cell); solve
    the velocity for that direction with no base momentum; response = flow imbalance of that velocity with
    `GivenTerms::kLeftOut`; make the response orthogonal to the kept responses, in the order they were kept,
    and normalise; `pressure -= (imbalance . response) x direction`. Keep the pair; when
    `kept_response_count` pairs are held, drop them all. The response is measured, not assumed, because the
    inner solve is only as exact as its tolerance. Return to step 9.
12. Write the outputs: apply `pressure::ApplyPressureOffset`, copy the accepted velocity (given faces take their
    velocity before pressure) and pressure into `pressure::SolvedArrays`, the coupling values into its spans and
    into `ViscousCouplingArrays`, then set `SolvedArrays::step_try` to the equations' step try (decision 39); fill
    `ViscosityResult` (`power_lost_to_viscosity` as one partial per cell block in the grid's fixed block order,
    then `math::TreeSum` over the partials). Nothing is written before this step; the mark is 0 from the start of
    the call.

Cancel. `*cancel_requested` is read before each inner solve of step 9 (on the GPU, inside the one small record
the CPU receives per outer iteration). When set, the solve stops and returns `kCancelled`; the outputs are
untouched, as for every other failure.

No time step limit comes from viscosity: the solve is implicit for any `dt`.

**Coupled terms (NEW, A24; replaces "Coupled terms are rejected (A18)").** The equations may hold
`BlockingMaterialFace` entries and `SealedGasBlob` entries (`plan-decisions.md` "Viscous liquids with blocking
materials and sealed gas (A24)"). Signs as pressure: `s = +1` for the low end, `flow_imbalance` inflow minus outflow.

- *Replaced (A26): the material face eliminated, and the slide at a liquid-material face.* (A24 text kept here:)
  > - *Material face `k`* (ends `a`, `b`; `A_k` blocked area, `m_k` face mass): `m_k v_k = m_k v_k_before + dt A_k (p_a -
  >   p_b)` holds no viscous term, so `v_k` is eliminated exactly, as in `SolvePressure`: each solved end's volume error
  >   gains `-s_e (A_k v_k - coverage_volume_rate)` (`kIncluded`) or `-s_e g_k (p_a - p_b)`, `g_k = dt A_k^2 / m_k`
  >   (m3/(Pa s); `kLeftOut`); an unsolved end is at pressure 0. Step 6's pressure diagonal gains `g_k` per solved end,
  >   not multiplied by `connection_scale` (the material has no viscous resistance; its face mass is its whole inertia).
  >   The inner velocity solve does not see the term.
  > - *At a liquid-material face* (follows solids 5.5a item 3, "tangential motion stays the set's own", A8): the liquid
  >   slides; a blocking material is not a `contact::Solid`, so an edge point beside it takes rule (b), as at a free
  >   surface. The stretch points read the material's blocked part through `solid_volume_rate`, at its velocity before
  >   pressure, as for a driven solid; the rate points do not change. The viscous normal stress of the material's own
  >   velocity change in the step, `(dt A_k / m_k)(p_a - p_b)`, is left out and is not given to the material: zero at
  >   rest and as viscosity goes to 0 (owner question, section 11).
- *Velocity unknowns (NEW, A26, A27).* `x = (u, w, xi)`: liquid faces; one `w` per `ViscousMaterialFace` (the near
  faces: per blocking set, the faces with face mass whose centre lies within `kFitReach` cell widths of the centre of a
  cell with `filled_volume > 0`: every face a liquid point can read; the rest of the material keeps its velocity after
  `CollideSolids` this step, the drag reaching it next step through its internal force); six per free solid (`V`,
  `Omega` about its start origin). Equations: `M x_after = M x_before - dt E^T W (E x + g) + dt D^T (p, q)`, `M =
  diag(face_inertia, face_mass, [m I3, 0; 0, I_start])`, `E = [E_u E_w E_s R]` (`R`: solid velocity at a point, `e_a . V
  + ((y - origin) x e_a) . Omega`), `D = [D_u D_w D_s]` (open areas, blocked areas `A_k` on the `BlockingMaterialFace`
  subset, the `FreeSolidPush` entries). A material's `w_before` already holds its internal force (`ApplyForces` ran
  first), so nothing is counted twice; the material has no rate point weight of its own. Nothing is eliminated (`w` and
  `xi` have viscous terms); cost one unknown per near face and six per solid. Six free motions per free solid (decision
  45). *Guided free solids (A59) moved to the solids group on 2026-12-21:* that group reduces the 6 x 6 block by the
  columns `J` of a solid's allowed motions (`xi = J q + xi_0`, block `J^T (M + dt R^T E_s^T W E_s R) J`, coefficients `R
  J`), in pressure and viscosity together. The layout keeps six entries per solid, so nothing built here changes then.
  The derivation as written on 2026-11-15 is in this file's history; reconcile-todo item 23 covers it when the group
  builds it.
- *Stick (NEW, A26, A27).* Rule (a) generalised. A missing face of kind (m2), a near material face `F` (step 3):
  the material's surface is taken on the face plane between `P` and `F`, `d = h / 2`, since the operator part has no
  material distance (`RatePointInputs` carries none; review 5, I2); the derivative is `(u_P - w_F) / d`, so the rate
  point has `-/+ 0.5 / d = -/+ 1 / h` on `P` and `+/- 1 / h` on the near face unknown `w_F` (the material's velocity
  at its surface; the set with the larger face mass when two hold `F`). A material surface off the face plane is
  Open. For a free solid (m3, then rule (a)) it is `(u_P - R xi (Q)) / d`. Using the material face one width away
  with `1 / cell_width` would undercount the interface shear by a factor 4 (the edge rate point weighs only the
  liquid half). Fitted points: a liquid-covered solid centre of a material takes the nearest
  near face of that axis (first order); of a free solid, `R xi` at the point. Driven and fixed solids stay in
  `rate_from_solids`. An inviscid liquid (`SolvePressure`) keeps sliding and the A18 elimination. CHANGED (A60): for a
  driven or fixed solid (and the domain box) the six coefficients `R` of the stick term are also stored beside the
  rate point (solid index and `R`, the "solid point coefficients" entry), while the known velocity stays in
  `rate_from_solids`; they are read only for the force report below. A rate point reading two different solids stores
  the lower solid index; the other's term stays in `rate_from_solids` (a free one at its velocity before pressure, as
  before) and its share of the force is not reported (Open).
- *Slip length (NEW, A53).* Rule (a) at a fixed or driven solid or the domain box with slip length `lambda`
  (`solid_slip_length[solid_index]`): the Navier slip condition `tau = (mu / lambda) u_slip`, the solid surface taken
  `lambda` farther away. The coefficient on `P` is `-/+ 0.5 / sqrt(d (d + lambda))` (decision 46; owner W2). Why: the
  edge point's weight `W = 4 mu V` holds the liquid volume `V = A d` between `P` and the solid surface (`A` the surface area the
  point stands for), so with coefficient `c` its force on `P` is `W c^2 (u_P - v)`. With `c = 0.5 / sqrt(d (d +
  lambda))` that is `mu A (u_P - v) / (d + lambda)`, the stress of the straight profile through `P` and the moved
  solid surface, and the power lost `W c^2 (u_P - v)^2 = mu A (u_P - v)^2 / (d + lambda)` is the bulk part `mu A d s^2` plus
  the slip part `(mu / lambda) A (lambda s)^2`, `s = (u_P - v) / (d + lambda)`. The rate form `c = 0.5 / (d +
  lambda)` gives a force low by `d / (d + lambda)`: the solid acts as slip length `2 lambda + lambda^2 / d` (`lambda =
  h` acts as `4 h`; wall-rules investigation, H4). So the stored rate at a slipping solid, `c (u_P - v)`, is an energy
  measure, not the shear rate `s / 2`; the two agree at `lambda = 0`. `lambda = +infinity` gives exactly 0
  (`sqrt(+infinity) = +infinity`, IEEE, no special case; `d = h / 2 > 0`) and the rate point reads nothing from that
  solid (free slip); `lambda = 0` gives `0.5 / d = 1 / h`, the stick rule unchanged. The term is a positive boundary
  term of the energy `sum W (E x + g)^2`, so `K` stays symmetric positive definite. The stored `R` (A60) carries the
  same coefficient, so the push on the solid is the same force. At solid planes on the cell face planes a straight Navier
  profile is then a discrete steady state (the bulk edge points are exact for it), so
  `CouettePartialSlip_NavierProfile` meets `1e-6` up to the solve tolerance. Free solids and blocking materials
  always stick (`d = h / 2`, A26, A27). Fitted points: the solid point is the surface point of the nearest solid of
  finite slip length (step 3), moved `lambda` farther into the solid along its normal and sorted by its surface point,
  so the fit reaches the solid's velocity `lambda` beyond the surface; the fitted force with a finite slip length is
  first order, not the exact force above (Open). A solid of slip
  length +infinity gives no solid point and no stick term, never an infinite position (`inf - inf` would give NaN in
  the independence tests). One slip length per solid (coordinator Ruling
  32, plan review 2): the domain box is one `contact::Solid` with one `solid_slip_length` entry for all its closed
  sides. A side that needs another slip length is its own fixed solid (a `contact::Box` with zero motion and its own
  entry), and the domain box's side there is open or lies beyond it: rule (a) keeps the lower index on a tie, so a
  closed domain side on the plane of a solid's face (both facing `P`) would take the rate point.
  A face given at a profile on a closed domain side (the channels' x ends, section 7) gets the profile in
  `velocity_before_pressure` and in the geometry's `solid_normal_velocity` there (`pressure/liquid_surface.h:118`), so
  its blocked area carries `solid_volume_rate = A x profile` (`pressure/liquid_surface_steps.h:400`) into the flow
  imbalance and the stretch points with one sign: a flow given at a moving speed through a side of the domain box, which stays at
  rest in contact (decision 47). The code has no open grid side with a given velocity: an open grid edge is air
  (`pressure/distance_to_surface_steps.h:789`). `main`'s Couette fixture does the same: a face of open area 0 carries
  the profile as its wall normal velocity (`main:native/tests/mac_viscous_traction_cases.h:235-236`). A face given in
  `velocity_before_pressure` only is a closed end for the flow imbalance: the joint solve then makes a return flow.
  A test scene's solid distance (the geometry) is the smallest `contact::ComputeDistanceToSolid`
  over the same solids, so the geometry and the rate points see one set of solids. A channel one cell across between
  two closed sides is closed whole (`pressure/geometry_clip_math.h:325-334`: a face piece between two solid planes,
  perpendicular to both, has open area 0, so its face inertia is 0 and it is given); every channel of section 7 is at
  least two cells across.
- *Force on every solid (NEW, A60; Uhlmann 2005 momentum exchange, Batty 2007's `J p`; `literature-practice.md` topic
  4).* After acceptance (step 12), per solid `s` of `inputs.solids`: `viscous_push_s = -dt R^T E_s^T W (E x + g)` over
  the rate points whose stored solid index is `s`, from the stored solid coefficients and the rate point rates at the
  accepted `x` (the same `(E x + g)` as `power_lost_to_viscosity`); with the stored scaling `sqrt(dt W)` both factors
  carry it, so the sum is `-sum (stored R entries)^T (stored rate)`. Six numbers (push about the solid's step-start
  origin). One partial per cell block per solid (the block's rate points in rate point order), then `math::TreeSum` over
  the partials in block order. (With guides, later, a guided solid reports all six: the guide's reaction is in them.)
  The pressure part is solids' (`PressureOnSolids`, the same `FreeSolidPush` and motion map entries). For a free solid
  `pressure_push + viscous_push = M (xi_after - xi_before_pressure)` holds to the inner solve's tolerance (its
  equation).
- *Sealed gas blob `j`*: one more unknown `q_j` (Pa above atmosphere) of the outer loop, kept, not eliminated. In
  `SolvePressure` the elimination uses the two-point weights `g_c` of its connections; here a connection's velocity
  answers its end pressures through the viscous velocity solve, so no such weight exists, and the blob is carried like
  an equation cell whose faces are its connections. Its far-end pressure in every push is `q_j + ref_c`; its equation
  `E_j = inflow_j(u) + heat_volume_rate + boundary_volume_rate - S_j (q_j - c_j)` (`kLeftOut`: `inflow_j(u) - S_j q_j`,
  open areas only), `S_j = V / (heat_ratio p0 dt)`; diagonal `S_j + sum_c g_c connection_scale_c`; start `c_j`. Blob
  sums by the per-group rule.
- *Solvable.* (A26, A27: `K` is over `x = (u, w, xi)` and `L` is gone, the material faces being in `K`.) The extended
  operator on `(p, q)` is `dt D K^-1 D^T + C + L` with `K = M + dt E^T W E` symmetric positive definite on solved faces,
  `D` the flow equations of cells and blobs (a blob's equation is the transpose of its push column), `C =
  diag(squeeze_allowance, S_j)`, `S_j > 0`, `L = sum_k g_k (e_a - e_b)(e_a - e_b)^T` (or `g_k e e^T`): symmetric
  positive semidefinite, null space only the constants of `kSealed` liquid blobs, which `ApplyZeroMeanToSealedBlobs`
  handles as before (a liquid blob joined to a gas blob is `kCanBeSqueezed`). The outer loop needs only a response
  linear in the direction; the inner solve is untouched.
- *Steps changed.* 6: the four-argument `ComputeOwnWeight`. 7: base momentum by the blob form of
  `ComputePressurePush` at `p = 0`, `q = 0`, `kIncluded`. 8: start `q = c_j`. 9: push of a trial `(p, q)` by the blob
  form with `kLeftOut`. 10: volume errors of cells and blobs, accepted by `CheckFlowImbalance` with the given `q`.
  11: blob entries of the direction `E_j / diagonal_j`; response by the blob form of `ComputeVolumeError`
  (`kLeftOut`); every dot is the cell part (block partials, `math::TreeSum`) plus the blob part (`math::TreeSum`
  over blobs in index order), added once in that order; kept pairs hold blob entries. (A26, A27: step 6 adds each
  material's `face_mass + sum of squared coefficients` and each solid's 6 x 6 block, factored once; the outer diagonal
  uses `material_face_scale = face_mass / velocity_diagonal` and leaves solids out; step 9 adds `ComputeCoupledPush`;
  steps 10 and 11 use `CoupledVelocities`; dots add the solids' part by `math::TreeSum` over solids; each solid's six
  sums by the per-group rule; step 12 writes `material_face_velocity_after_solve` and `free_solid_motion`.) (A60:
  step 12 also forms `viscous_push_on_solids`.) 12: each blocking-material face's velocity is the solved `w` of the
  material face pointing at it (A26; `ComputeBlockingMaterialVelocities`, the A24 elimination, is not called), `q`
  copied to `sealed_gas_pressure`, both only on success. No path of this module reads sealed gas one step late; open gas, slivers, held blobs and cells touching
  gas still reach the liquid through `gas_pressure_above_atmosphere` and `holds_tracked_gas`, as for `SolvePressure`.

**The solve in pieces (A15; deferred whole on 2026-12-21, decision 40).** Pressure's batched passes on the GPU
return `kRunOnCallFailed` (pressure ledger Ruling 119), so a viscous solve in batches cannot run on the GPU, and a
CPU-only batched form serves no memory limit (a CPU batched run computes on whole CPU arrays). `BuildViscosityBuffers`
fails `kSolveInBatchesNotSupported` for `max_loaded_blocks > 0`; a viscous scene must fit in one piece (at 190 kB a
block with the solves whole: about 2.7 million cells on 8 GB, 8 million on 24 GB). Kept now, at no cost, so that a
later batched form gives the same bytes: rate points ordered by block, the list by face rebuilt from piece indexes
that follow the whole order, and every dot and the power lost as block partials then `math::TreeSum` (decision 9).
The method of the batched form as written on 2026-11-14 is in this file's history.

**5.6 The liquid surface and other materials.** Rate point weights use liquid volume, so air carries no drag
and the surface is free of viscous force without any extra equation; the pressure equations hold the air
pressure and the surface tension jump there. Solving both together is what gives the complete condition at
the surface (drag plus pressure equals the outside pressure). Between two viscosities the edge weight is the
volume-weighted harmonic mean and the stretch weights differ per cell; no jump term is stored (the unused
`normal_viscous_jump_tail_to_head` field is not ported; `pressure::MaterialBoundary` has no viscous term).
Several liquids and mixtures: step 1. A liquid ingredient is viscous exactly when its viscosity is above 0 (A25);
the step decides once per run. Snow: zero viscosity, its response comes through `ApplyForces`. Fixed
and driven solids: known velocities in step 3 and step 5. Gas: zero viscosity; gas marker sets are not passed
in `cells_from_particles` (A10), so gas never enters a cell's mixture viscosity, and the gas solve runs after
this one as the gas design orders them; a sealed gas blob beside the liquid is an unknown of this solve (A24,
"Coupled terms"). Snow and springy solids: their inertia enters through material faces (A24).

**5.7 Capability exclusions** (four, all geometric; A24 removed the snow entry, A27 the free-solid entry; the thin
solid added by decision 46). `CheckViscosityCanRun` rejects, each with its own error, in the order of
`ViscosityError`. Three are lifted in their own tasks, the inclined solid first, then solids through cells, then the
size change, by deleting the line in the same commit that makes its test meet the target below (decision 41); the
thin solid is not lifted in this module. A miss leaves the exclusion in place; the test lands known
open (`DISABLED_<Name>_KnownOpen`, a `WILL_FAIL` ctest entry, the measured numbers in `docs/known-open-physics.md`),
and the module goes on.

| Error | From `main` | Test that lifts it | Target |
|---|---|---|---|
| (`kFreeSolidNotSupported`, removed by A27: the solid is in the solve) | `liquid_substep_3d.cc:1762` | `ViscosityScene, BoxInLiquidBlock_MomentumChangedOnlyAtAirEnds` and the rigid-body scenes pass | - |
| `kInclinedSolidNotSupported` | `liquid_substep_3d_cpu.cc:657` | linear shear between two plates 0.25 m apart, tilted 30 degrees about Y, the upper moving at 0.5 m/s along its plane; w 1/32, viscosity 1, dt 0.005, started at the linear profile: surface force per area in the middle third `mu U / spacing = 2 Pa`. Scene (plan review 1): domain [0, 1] x [0, 1/8] x [0, 1] m (32 x 4 x 32 cells), 1000 kg/m3, no gravity, 10 steps; `n = (-sin 30, 0, cos 30)`, `t = (cos 30, 0, sin 30)`; the lower plate a fixed box 0.25 m thick whose liquid side is the plane through (0.5, 0, 0.375) with normal `n`; the upper plate the plane 0.25 m farther along `n`, three driven boxes 0.25 m thick moving at 0.5 `t`, the middle one 1/3 m long along `t` and centred on x 0.5, the outer two running past the domain; both plates past the domain in y; y and x sides closed by the domain box, slip length +infinity; the X faces of the x sides between the plates given at the linear profile in both arrays (`velocity_before_pressure` and the geometry's `solid_normal_velocity`, decision 47). Boxes in ascending solid index along `t` (lower, middle, upper end), so a seam moves the middle strip rather than shortening it; a rate point beside two boxes takes the nearest (contact's nearest-solid search, the lower index on a tie) and stores the lower index (decision 26), so a cell across a seam gives its share to one box (up to `(w / 2) / (1/3 m)` = 4.7 % per seam). Measured: the middle box's viscous push along `t` over `dt` and its liquid-covered area 1/24 m2; printed beside it, the three upper boxes' sum over the liquid-covered part of the plate within the domain (`1/cos 30 x 1/8` = 0.1443 m2) | 10 % |
| `kSolidThroughCellsNotSupported` (one flag, one error for fixed and driven solids, decision 46) | `:2907` | plates off the cell face planes, through fitted points: the shear channel `ShearChannelSettings` with `kSameSize`, n 32, ratio 1, dt 0.005: 2 x 2 x 32 cells of 1/32 m, viscosity 1, 1000 kg/m3, no gravity, 10 steps; the base a fixed box below z 0 (slip length 0), the domain box slip length +infinity with its x and y sides closed and its bottom and top open (Ruling 32); the plate a driven box from `z_w` to past the domain top, moving +x at 1 m/s, running past both x ends and both y sides, in place of the channel's top `FlatSolid`; three runs, `z_w` 0.53, 0.51 and 0.515625 (0.96, 0.32 and 0.5 of a cell into cell 16), each face started at `u_x = min(z, z_w) / z_w`; inlet and outlet X faces given at that profile below the plate, in both arrays (decision 47). The strip is x- and y-invariant with given ends, so the middle third equals the whole: measured, the plate's and the base box's viscous push along x over `dt` and the area 1/256 m2, against `1 / z_w` Pa (a 1D model of the fitted points gives about 4.0 %, 0.8 % and 1.5 % low, an estimate of the wall-rules investigation). Also a build-only run: `BuildRatePoints` succeeds (no `kTooFewNearbyFaces`) on 20 seeded channels n 32 each with one fixed axis-aligned box of random size (1.5 to 4 cells a side) and place off the cell planes | 5 % each run |
| `kSizeChangeNotSupported` | `liquid_adaptive_step_3d.cc:261, 461` | linear shear with the viscosity change on a size change (ratios 1, 10, 1000; n 16 and 32; force `2 / (1 + 1/ratio)`) and planar extension with cells twice as wide past the change (force per area normal to the change continuous, mean and largest; sideways 1 %, as `main`) | 10 % |
| `kThinSolidNotSupported` (decision 46) | none (`main` has no solid shear) | not lifted in this module: on the cell planes such a solid splits the edges beside it (`kLiquidAtEdgeNotConnected`), off them a rate point reads shear across it; two rate points per split edge are later work (Open); listed in `docs/known-open-physics.md` | - |
| `kSolveInBatchesNotSupported` | none | not a geometric exclusion: returned by `BuildViscosityBuffers` until the batched layout is built (decision 40); listed in `docs/known-open-physics.md` | - |

How the step fills the flags (decision 41). `has_inclined_solid`: a solid touching viscous liquid whose surface is
not aligned with the world axes. That is a box or a plane whose axes are not the world axes, every round solid
(`kSphere`, `kCylinder`, A74: inclined almost everywhere on its surface), and every free solid, because it may turn
(solids' "or it turns", 08:302; no guide holds a turn in this build). `has_solid_through_cells` (decision 46): a
fixed or driven solid whose own axes are the world axes up to quarter turns (`kBox`, `kFlatSolid`, `kPlate`, the
domain box's closed sides) with a plane off the face planes of a cell of viscous liquid that the plane touches at
the step start. A cell of width `w` has its face planes at `o + k w` (`o` the grid origin on that axis, `k` whole);
the plane at world coordinate `p` is off them when `t = (p - o) / w` has `|t - round(t)| > kSolidPlaneTolerance`, so
a plane at 0.1 m with `w` 0.005 m is on them despite round-off (every viscosity test scene with a solid plane sets a solid distance within the tolerance of 0, on the smallest cell width of the scene, to exactly 0 and runs a closed-face pre-check: plan Task 13; see Open). A driven solid whose velocity has a component along
the normal of such a plane, or that turns, also counts (it leaves the planes within the step); a round driven solid
always counts. At the step start this agrees with the build's test (step 3, a cell crossed by a solid) for those
solids; plan Task 14a checks both on each side of the tolerance. `has_size_change_at_surface_solid_or_viscosity_change`:
a size change that the liquid surface, a solid or a change of cell viscosity touches.
`has_thin_solid_in_viscous_liquid`: a `kPlate` or a `kBox` thinner than a cell of viscous liquid it touches along one
of its own axes (a plate's thickness, a box's `2 x half_size` there), with cells of viscous liquid on both of its sides
along that axis (fixed, driven or free). So, until the inclined lift passes, a scene with a free solid or a round solid in
viscous liquid is rejected by the step, while the module's own tests of those solids (they call the solve directly)
pass; if the lift misses, A27 and A74 are built and tested but closed to users, and `docs/known-open-physics.md` says
so.

Bulk viscous liquid across a size change, away from the surface, solids and viscosity changes, is allowed
from the first commit. The rate points for all cases are built by the rules above; only the check keeps them
out of a run. Snow (`main`'s `liquid_substep_3d.cc:1770`) is not excluded (A24): its test, syrup on a snow bed at
rest, is a passing scene test.

**5.8 When viscosity is not visible (NEW, A57; replaces A25's threshold).** The planner's advice (`viscosity_advice.h`)
compares a liquid's viscosity with the smoothing the particle-grid transfer already applies. Derivation (this
project's, from the XPIC filter analysis of Hammerquist and Nairn 2017; not a published figure): a quadratic B-spline
has Fourier transform `sinc^3`, so one grid-to-particle-to-grid round trip filters a mode of angular wavenumber
`kappa` by `sinc^6(k h) ~ 1 - (kappa h)^2 / 4` (`sinc(x) = sin(pi x) / (pi x)`, `k` in cycles per cell, `kappa = 2 pi
k / h`, `sinc(x)^6 ~ 1 - (pi x)^2`); one implicit diffusion step damps it by `1 - nu kappa^2 dt` to first order;
equating the two gives `nu_PIC = h^2 / (4 dt)`, and a liquid that keeps share `alpha` of its own velocity
(`own_motion_kept`) is filtered on the remaining `1 - alpha`, so `nu_num = (1 - alpha) h^2 / (4 dt)` and `r = nu /
nu_num = 4 N / (1 - alpha)`. In 3D the filter is a product per axis and the leading term the same Laplacian, so `r`
does not depend on scale for resolved features. It assumes uniform particles of equal mass (as XPIC does): true
within each cell, which holds about eight particles of its own size (rest volume `(w/2)³`, A65), so `h` is the
smallest cell width, where the surface and the smallest features are (replaced: "uniform particles of equal mass"
read as one particle size everywhere). The
largest step gives the smallest `nu_num`, so `r` is a lower bound. The second number is the decay of the smallest
faithfully kept feature, a sine `kSmallestVisibleWavelengthInCells = 4` cells long, over the run's duration `T`:
`1 - exp(-nu (2 pi / (4 h))^2 T) = -expm1(-pi^2 D / 4)`, `D = nu T / h^2`. Advice to set viscosity to 0 when `r <
0.1` or that change `< 0.01`; the threshold `D` is `4 ln(1 / 0.99) / pi^2 = 4.0732477e-3`. The Reynolds number
`U L / nu`, `U = sqrt(2 g L)`, L the domain box's smallest extent, is printed for information. Viscosity 0 also
moves the liquid to `SolvePressure`, where it slides along solids instead of sticking; the printed lines say so.

## 6. CPU and GPU

Shared (`deformation_rate.h`, `fitted_change.h`, `viscous_solid_types.h`): the two weight formulas, mixture viscosity,
the fit, the solid records; the per-cell rate point builder (`BuildRatePointsOfCell`, private, in
`rate_point_steps.h`) and the per-point, per-face and per-block bodies of the passes and the solves (private
`_steps.h` files). All are C++20 with no `std::expected`; the host entry points return `std::expected`. Loops and
storage are not shared.

Data in `ViscosityBuffers`, same arrays on both processors, all owned by the buffers and reused every step:

| Array | Element | Count |
|---|---|---|
| `cell_viscosity` | `double` | cells |
| `points` | `DeformationRatePoint` (40 bytes) | rate points |
| `coefficients` (by rate point), `point_uses` (by face) | `{int32, double}` (16 bytes) | coefficients, each list |
| `first_use_of_face` | `int32` | faces + 1 |
| `point_rate` | `double` | rate points |
| `face_inertia`, `velocity_diagonal`, `base_momentum`, `momentum`, trial velocity, error, scaled error, direction, operator output | `double` | faces x 9 |
| pressure trial, imbalance, pressure diagonal, kept directions and responses | `double` | cells x (3 + 2 x 32) |
| the same per sealed gas blob (A24) | `double` | `max_sealed_gas_blobs` x 70 |
| material face vectors (A26) | `double` | `max_material_faces` x 12, plus a 16-byte entry |
| free solid vectors, 6 x 6 block and factor (A27) | `double` | `max_free_solids` x (12 x 6 + 2 x 36) |
| solid point coefficients (A60) | solid index + 6 `double` (52 B) | rate points |
| solid viscous push partials (A60) | 6 `double` | cell blocks x `max_solids` |
| viscous push on solids (A60) | 6 `double`, on the processor and a CPU copy | `max_solids` |
| status record (GPU) | one `ViscosityFailure` and a key | 1 |

Sizing for the syrup scene (decision 6): 0.5 million cells, 1.5 million faces, about 3 million rate points and 13
million coefficients. The table, with A60's 52 bytes beside every rate point, sums to about 2,180 bytes a cell:
1.09 GB (2026-12-21; the earlier "roughly 0.9 GB" left out the solid point coefficients). The kept directions and
responses of the outer loop are 512 bytes a cell of it. `ComputeViscosityBufferBytes` returns the exact figure.

The inner solve's limit of 256 iterations, checked at the syrup scene's finest cells (2026-12-21, an estimate from
the standard bound of conjugate gradients with a diagonal scaling at a tolerance of 1e-10, about `12 sqrt(1 + 24
N)` iterations with `N = nu dt / h^2`, `nu = 10 / 1400` m2/s): at 1.25 mm and a 5 ms step `N = 22.9` and the bound is
281, above 256; the bound meets 256 up to a step of about 4.1 ms (at 1 ms it is 126; at 2.5 mm and 5 ms, 140). Real
counts are often below the bound. The limit stays 256: a step that needs more fails `kVelocitySolveDidNotConverge`,
whose message says to shorten the step. Every scene test prints its outer and inner counts, and the GPU run of the
syrup sizing (section 7) measures them; the decision on the limit and on the outer direction is taken on those
numbers (decision 36).

CPU: build loops over cells of the block range in (block index, `CellId`) order. The point pass and the face pass
each write one destination per iteration, so they may be split across threads by destination; every sum has one
thread and a fixed order (D18).

GPU: build is one thread per cell (count, then an integer prefix sum, then write), then `BuildGroupsByDestination`
for the list by face; integer keys only, so the layout is identical on every run. Operator: one thread per rate
point, then one thread per face, both gathering, so there are no floating-point atomics. Vector updates are one
thread per element. Dot products are block partials then `math::TreeSum` (decision 9); largest values use
`ComputeLargestMagnitude`. The whole of steps 6 to 12 stays on the GPU; per outer iteration the CPU receives one
small record (two imbalance norms, inner iteration count, error code) to decide whether to continue, and reads
`*cancel_requested` before launching the next inner solve. A failing item offers its key (pass, then item) to the
buffers' status record; the smallest key wins. Nothing is allocated after `BuildViscosityBuffers` (pressure ledger
Ruling 95), and every buffer is a piece of the run's `RunMemory` (A58). The per-solid viscous push comes back in one
counted read of `48 x max_solids` bytes after acceptance, like the free-solid motion.

Block ranges: build and both operator passes work on `block_range`. Border cells are one layer of cells at
the biggest cell size present in the range; that covers the cells around every edge and the `kFitReach`
search. Border face velocities are read, never written. The outer and inner loops are global:
`SolveViscosityAndPressure` runs on the whole grid (`block_range` = all blocks) on the run's processor, in one
piece. A run is all CPU or all GPU (A17): the only transfers are the small per-outer-iteration record and the
counted reads after acceptance.

The batched layout (A15) is deferred (decision 40). The order rules of decision 9 stay, so a later batched form
gives the same bytes as one piece for the build, one operator use and the power lost.

Tolerance, CPU against GPU: rate point coefficients and weights `1e-15 + 1e-13 x |value|`; one operator use the
same; solved velocity `1e-9 m/s + 1e-7 x largest speed`; pressure `1e-6 Pa + 1e-6 x largest pressure`.
The last two are solve tolerances, not rounding, and are calibrated by the owner's run.

## 7. Tests

Every test runs in this module, on the CPU, with hand-built inputs (plan rule 7: no later module is stubbed), unless it
is marked "later". Every scene test of the joint solve prints its outer and inner iteration counts (decision 36).
CPU sizes (coordinator Ruling 23, 2026-12-21): each functional scene runs within 60 s in release on the CPU. Where a
test's size below cannot, the plan's task gives the largest size that fits (domain, cell width, poses, ends, dt, step
count) and each expected value that depends on it; the test's own size is then a GPU-run item in `docs/gpu-runs.md`. Tests
that need fitted points at inclined solid surfaces (the sphere, the cylinder) come after the inclined lift and share its
known-open fallback (Ruling 24). Multi-step scenes with a free solid hold its pose and the liquid geometry built at the
start (coordinator Ruling 33): each step only the velocities advance (the velocity before pressure is the last solved
velocity plus `g dt`; a free solid's motion before pressure its last solved motion plus `g dt` on V; g is 0 in the
scenes without gravity). So an axis-aligned free cube stays axis-aligned and, with its faces on the cell planes, its edge points need no inclined lift; a
moving pose waits for the solids plan, which builds the step that moves it.
Analytic, on the CPU, each on a same-size grid and on a grid with one size change through the bulk (Z up;
shear cases use velocity along X varying with Z). "Energy balance", "Free surface, stretched layer" and "Syrup at
rest" run on the same-size grid when they land (plan Task 36) and on the size-change grid with the size-change lift
(plan Task 40), where their size change meets the surface or a solid. Rigid motion runs on a liquid block in air,
with no solid touching the liquid (plan review 2): beside a solid at rest a rate point reads the solid, and its rate is
not zero:

| Test | Setup | Expected | Tolerance |
|---|---|---|---|
| Rigid translation | uniform velocity; a liquid block in air (no gravity, no solid touching it) | every rate point rate 0; power lost 0 | `1e-13 x speed / cell_width` |
| Rigid rotation | about Z and about a tilted axis, rate 1 rad/s; the same liquid block in air | every rate point rate 0; power lost 0; `SolveViscosityAndPressure` leaves it unchanged (rule (b) and the fit are exact for a linear field; the surface cells hold the reference pressure) | rate `1e-12`; velocity `1e-9` relative |
| Linear shear | `u_x = shear x z`; a fixed base box below the liquid and a driven top `FlatSolid`, each slip length 0; the domain box (x ends, y sides) slip length +infinity | every XZ rate point equals `shear / 2`; power lost `= viscosity x shear^2 x volume`; velocity unchanged | `1e-10` relative |
| Linear shear, two viscosities | ratios 1, 10, 1000; 16 and 32 cells; steps 0.005 and 0.0025 s | surface force per area `2 / (1 + 1/ratio)` | 5 % of the scale (as `main`) |
| Planar extension, two viscosities | same grid of cases | force per area normal to the change continuous | 5 % mean, 10 % largest; sideways 1 % (as `main`) |
| Shear wave decay | `u_x = sin(k z)`, one step | amplitude times `1 / (1 + dt nu k_h^2)`, `k_h = (2 / h) sin(k h / 2)` | `1e-9` relative |
| Stretch points match pressure | random velocity that keeps the given velocity at face pieces that are not connections, partly filled cells; again with a driven solid at 0.1 m/s | in every cell with an equation, `flow_imbalance[c] == -open_volume[c] x (sum of the three stretch rates of c, rate_from_solids included)` (`ComputeFlowImbalance` is inflow minus outflow, and 0 in a cell without an equation, whose stretch points are not compared; a test of absolute values accepts the wrong sign) | `1e-12` relative |
| Symmetric and never negative | random `x`, `y` | `x.(K y) = y.(K x)`; `x.(K x) >= 0` | `1e-12` relative |
| Energy balance | driven side, one step | change in kinetic energy `= dt x solid work - dt x power lost - half |change|^2 in face mass` | `1e-10` relative |
| Free surface, stretched layer | `u_x = a x`, `u_z = -a z`, surface on top through partly filled cells | pressure in surface cells `= outside - 2 viscosity a` | 5 % |
| Syrup at rest | column under gravity, free surface | speeds stay below `1e-9 m/s` | absolute |
| Nearly inviscid | viscosity `1e-12 Pa s` | same velocity and pressure as `SolvePressure` | the pressure stop rule |
| `ComputeViscousEffectPerStep, MatchesDefinition` (A25) | (1e-3, 0.01, 1000, 0.01); (10, 0.01, 1400, 0.01) | 1e-4; 0.714285714... | `1e-15` relative |
| `ViscosityAdvice, Constants_AsDecided` (A57) | the three constants | 0.1, 4, 0.01 | exact |
| `ComputeViscosityToSmoothingRatio, WaterAtOneCentimetre_Is0p008` (A57) | `N` 1e-4, `own_motion_kept` 0.95 | 0.008 | `1e-12` relative |
| `ComputeViscosityToSmoothingRatio, KeepsAllOwnMotion_IsEmpty` (A57) | `N` 1e-4, `own_motion_kept` 1 | empty | exact |
| `ComputeFourCellFeatureChange, Water_Is0p2187` (A57) | 1e-3 Pa s, 1000 kg/m3, 10 s, 0.01 m | `-expm1(-pi^2 0.1 / 4)` = 0.2186563 | `1e-12` relative |
| `ComputeFourCellFeatureChange, ThresholdAtDOf4p073e-3` (A57) | viscosity `1000 x 0.01^2 x D / 1 s` with `D = 4 log(1 / 0.99) / pi^2` (4.0732477e-3), 1000 kg/m3, 1 s, 0.01 m | 0.01 | `1e-12` relative |
| `ComputeReynoldsNumber, WaterInOneMetreBox_Is4p43e6` (A57) | 1e-3 Pa s, 1000 kg/m3, 1 m, 9.81 | `sqrt(19.62) / 1e-6` = 4.4294469e6 | `1e-12` relative |
| Each error | one case per `ViscosityError` value, including null `cell_eighths` and a `block_range` short of the whole grid (`kBadInput`), an input of another grid version (`kWrongGridVersion`), and for each marked input (geometry, cell amounts, equations, the buffers' rate points) a mark of 0 and a mark of another try or build (`kWrongStageOrder`); each `kInternalFault` state through a private form | that error, the smallest key, outputs untouched, `SolvedArrays::step_try` 0 | exact |
| `ToViscosityFailure`, every pressure value | a hand table of the 19 `PressureError` values (section 3) | the mapped value; indexes, magnitude and limit carried over | exact |
| `BuildViscosityBuffers, MaxLoadedBlocksAboveZero_IsSolveInBatchesNotSupported` | `max_loaded_blocks` 1 | `kSolveInBatchesNotSupported` | exact |
| `viscosity-pressure-include` (the rule's own test, `tools/check_rules_test.py`) | an operator file including `pressure_equations.h`; `solve_viscosity_and_pressure_cpu.cc` including it; an operator file including `geometry_types.h`; a test file including it | FAIL; pass; pass; pass | exact |
| Each exclusion | one scene summary per line of 5.7 (four) | rejected with its error, in enum order | exact |
| `ViscositySceneSummary`, flags of 5.7 | the step's rule written out in the test: a free box at rest, a sphere, an axis-aligned driven box, a box turned 30 degrees; a fixed box with a plane `0.3 w` off the cell planes, the same `0.5 x kSolidPlaneTolerance x w` off and `2 x kSolidPlaneTolerance x w` off, a plane at 0.1 m with `w` 0.005 m, an axis-aligned driven box moving along its plane and one moving along its normal, a round driven solid; a plate `0.5 w` thick with viscous liquid on both sides, the same `1.5 w` thick, the same `0.5 w` thick with liquid on one side (decision 46) | `has_inclined_solid` true, true, false, true; `has_solid_through_cells` true, false, true, false, false, true, true; `has_thin_solid_in_viscous_liquid` true, false, false | exact |
| Cancel | flag set before the first inner solve; flag set during the third outer iteration | `kCancelled`; every array of `SolvedArrays` and `ViscousCouplingArrays` byte-identical to before the call; mark 0 | exact |
| Fitted change, exact reference | `reference/viscosity/fitted_change.py` (standard library `fractions`), cases in `tests/viscosity/data/fitted_change_cases.txt`: a regular set, a tie at equal distance (lower face place first), a set whose third candidate is dependent at just below `kFitIndependence` and a fourth just above, a coplanar set (`kTooFewNearbyFaces`), a solid point | the chosen four and the twelve coefficients equal the exact fractions rounded once | `1e-15` relative |
| Stable codes | every `ViscosityError` value | `ToName` is the enumerator's name without `k` in lower snake case; all names distinct | exact |
| Material sets | syrup and water (two liquid materials) in the one liquid material set; then a gas marker set beside it, not passed | cell viscosity is the volume-weighted mixture of the two in shared cells; adding the gas set changes no byte | `1e-15` relative; exact |
| Sticks to solids | linear shear on a same-size grid between a fixed base box and a driven top solid (neither a domain side; Ruling 32) | liquid at the solid moves with it; same profile as on a mixed-size grid | `1e-10` relative |
| `ViscosityScene, RatePointsPerRange_SameBytesAsWholeGrid` (A15; replaces the retired "One piece and batched, byte-identical" test) | two-viscosity shear, n 32, ratio 10: `BuildRatePoints` per range of 4 blocks (`grid::BuildRanges`), each into its own buffers | their rate points concatenated in range order equal the whole-grid rate points | bytes |
| `BuildRatePoints, RatePointsOrderedByBlockThenCellIdThenKindThenAxes` (A15) | any scene | order of step 4 | exact |

Coupled terms (NEW, A24), on the CPU. Material faces are solved unknowns (A26), so the A24 elimination is no longer tested here:

| Test | Setup | Expected | Tolerance |
|---|---|---|---|
| `SolveViscosityAndPressure, CouplingAbsent_SameBytesAsBefore` | earlier cases, empty spans | identical bytes | exact |
| `SolveViscosityAndPressure, NearlyInviscidCoupled_EqualsSolvePressure` | `1e-12 Pa s`; pressure plan's snow layer (one step from `x* + 0.1 w`), gas column (one step), heated pocket | equal to `SolvePressure` with the same coupling | the pressure stop rule; material velocity with the velocity bound, `sealed_gas_pressure` with the pressure bound |
| `SolveViscosityAndPressure, ResponseIsLinearWithCouplingTerms` | layer (1 Pa s) and column (0.1 Pa s), carried 50 Pa, blob carried 3 Pa, heat on | response linear in the direction, blob entries included | `1e-10` relative |
| `SolveViscosityAndPressure, BlockingVelocityIsSolvedMaterialFaceAndBlobEquationAccepted`; `CouplingSpansWrongSize_IsBadInput`; `CancelWithCoupling_AllOutputsUntouched` | | entry k of `blocking_material_velocity_after_pressure` equals the solved velocity of the material face pointing at k; blob equation accepted; `kBadInput`; four outputs unchanged | bytes; exact |
| `ViscosityScene, ViscousLiquidOnSpringyLayer_InterfaceHoldsAndCarriesTheWeight` (A26: the layer declared springy) | pressure plan's layer, liquid 10 Pa s, 1000 kg/m3, 500 steps at rest | `|x_n - x*| <= 1.3e-7 m`; interface 1962 Pa; push per area `-p_1` (the hydrostatic state has no velocity gradient, so it solves the joint system) | as pressure: twice the pressure bound; `1e-9` relative |
| `ViscosityScene, LightLayerInViscousLiquid_FloatsAtDisplacedDepth` | floating layer, liquid 1 Pa s | `z_b* = 0.1375`, `h_r - z_c = 0.2 t` | `1e-6 w` each step |
| `ViscosityScene, LightLayerInViscousLiquid_DecaysAtLeastAsFastAsInviscid` | start `z_b* - 0.2 w`, 500 steps, viscous and inviscid runs | per window of 100 steps, amplitude `<=` the inviscid one `+ 1e-6 w`; last 100 `<= 1.02 x 0.2 w` | as stated |
| `ViscosityScene, SealedGasAboveViscousColumn_PeriodAndDamping` | gas column, water at `mu = 0.1 Pa s`: plug by symmetry, drag `c = 128 mu w = 0.32 N s/m`; `dt = 0.1 / omega`; backward Euler factor `1 / sqrt(1 + a + b)`, `a = c dt / m = 9.3072e-4`, `b = 0.01`, phase `acos((2 + a) / (2 sqrt(1 + a + b)))` | factor 0.994579 (inviscid 0.995037); period 0.091720 s, within 0.1 % of the inviscid 0.091677 s; amplitude never above the previous period's nor the inviscid run's | `1e-4` relative; 0.05 % |
| `ViscosityScene, SealedGasAboveViscousColumn_StableWhereLagGrows` | same, `dt = 4 / omega`, 79 steps | factor `1 / sqrt(17 + a) = 0.242270` (`a = 0.037229`); never grows | `1e-4` |
| `ViscosityScene, SealedGasHeatedAboveSyrup_RisesInTheSameSolve` | heated pocket, syrup 10 Pa s 1400 kg/m3, `dt` 0.03 s | `sealed_gas_pressure` 6.5625 Pa; liquid `6.5625 + 1400 g (0.2 - z)`; velocity 0 | `1e-9` relative; pressure bound; velocity bound |
| `ViscosityScene, SyrupOnSnowBed_StaysAtRest` (was the snow exclusion's lifting test) | syrup column on a snow bed of material faces | every liquid and material speed `<= 1e-9 m/s`; the bed carries the weight | absolute; pressure bound |

Sticking and free solids (NEW, A26, A27). Snow appears only in `SyrupOnSnowBed_StaysAtRest`
(owner note); the analytic scenes use springy solids and rigid bodies.

| Test | Setup | Expected | Tolerance |
|---|---|---|---|
| `BuildRatePoints, RigidTranslationWithLayerAndBox_EveryRateZero`; `RigidRotationWithBox_EveryRateZero` | a liquid block in air with a springy layer and a free box inside it, moving (or turning) together; no solid at rest touches the liquid | every rate 0 | `1e-13 x speed / w`; `1e-12` |
| `BuildRatePoints, LayerInterface_StickAtHalfWidth` | the liquid face and the layer face (m2), the layer's top on a cell face plane: the material's surface taken on the face plane, `d = w/2` (decision 46) | `+-0.5 / (w/2)` on the liquid face and the layer face | exact |
| `ComputeMomentumFromVelocity, SymmetricWithMaterialAndSolids`; `SolveViscosityAndPressure, ResponseIsLinearWithMaterialAndSolids` | random `x = (u, w, xi)` | symmetric, never negative; linear response | `1e-12`; `1e-10` |
| `SolveViscosityAndPressure, NearlyInviscidWithLayerAndBox_EqualsSolvePressure` | `1e-12 Pa s`, springy layer and free box | equal to `SolvePressure` (elimination and rank-one term) | the pressure stop rule |
| `ViscosityScene, SpringyLayerDraggedByShear_ReachesLiquidSpeed` | one-cell springy layer, `sigma` 50 kg/m2, liquid `H = 2 w = 0.005 m`, `mu` 1, plate at `U = 1e-3 m/s`, `dt` 0.01 | `sigma_eff = 51.5625`, `T = sigma_eff H / mu = 0.25781 s`; `V(T) = 0.632 U`; per-step factor of `U - V` 0.96266; a 1D implicit reference per step | 3 %; 0.5 %; 2 % |
| Later (solids: needs `CollideSolids` and friction): `ViscosityScene, ViscousBlockOnTiltedLayer_DoesNotSlide`; `InviscidBlockOnTiltedLayer_Slides` | gravity at 30 degrees, springy layer held by friction 0.7, block 0.04 x 0.04 x 0.02 m; `mu` 1000, `rho` 1400 / viscosity 0 | speeds `<= 1.511e-3 m/s` (steady film of height 0.02 m, 10 % allowance); inviscid centre velocity `g sin 30 t = 0.4905 m/s` at 0.1 s | bound; 1 % |
| `ViscosityScene, CubeSettlingInSyrup_StokesLinearity`; `NearWallCorrectedStokes` | cube 0.02 m, 2800 in 1400, `mu` 10, box 0.12 x 0.12 x 0.2 m, 8 cells across | speed ratio 2 for `mu` 10/20 and for density excess doubled; terminal in `[0.7, 1.2] x 0.02405 m/s` (Stokes with shape factor 1.08 and Faxen's correction 0.5529; a bound) | 2 %, 3 %; bound |
| `ViscosityScene, NeutralCubeInShear_TurnsAtHalfTheShearRate` | cube 0.02 m neutrally buoyant, shear rate 0.2 1/s, pose held (it stays axis-aligned, its faces on the cell planes: edge points, no inclined lift needed); the cube is centred at 9.5 cell widths so that its faces lie on cell planes | turn rate 0.1 rad/s (exact for cubic symmetry in Stokes flow) | 5 % |
| `ViscosityScene, FloatingBoxInSyrup_SameRestAsInviscid` | box 500 kg/m3, 0.04 m, liquid 1000 kg/m3 at 10 Pa s, at its 0.02 m draft | as the inviscid run | `1e-6 w`; velocity bound |
| `ViscosityScene, BoxInLiquidBlock_MomentumChangedOnlyAtAirEnds` | no gravity; box (then springy cube) moving in a liquid block | momentum change of the liquid and the box = the push at the faces whose end is air; turning likewise | `1e-10` relative |

Force on solids, slip, memory (NEW, A53, A58, A60), on the CPU. The sphere and the cylinder are round, so the step rejects their scenes until the inclined lift passes (5.7); these tests call the solve directly:

| Test | Setup | Expected | Tolerance |
|---|---|---|---|
| `SolveViscosityAndPressure, FreeBox_PressurePlusViscousPushIsMomentumChange` (A60) | settling cube, one step | `pressure_push + viscous_push = m (V_after - V_start) - dt (m g + steady_force)` and `I_start (Omega_after - Omega_before_pressure)` (pressure part summed in the test from the cube's `FreeSolidPush` entries and the accepted pressure) | `velocity_tolerance x` largest momentum entry |
| `SolveViscosityAndPressure, ViscousPushOnSolids_OnePerSolidInOrder` (A60) | the neutral cube in shear above: the domain box (slip length +infinity), the fixed base box, the driven top plate, the free cube | four entries in `inputs.solids` order; plate and base box pushes opposite within the cube's share; entries 0 for a solid no rate point reads (the domain box: its coefficients are `0.5 / sqrt(d (d + infinity))` = 0) | `1e-10` relative |
| `LiquidForce, ShearedPlate_IsMuAUOverH` (A60) | liquid x, y in [0, 0.2], z in [0, 0.1] m, w 0.0125; inlet and outlet given X faces carrying `u = U z / H` in both arrays (decision 47); one air layer beyond each y side; the domain box (slip length 0, top open as the `ClosedSides` default) is the one solid of the bottom side and the x ends, the liquid touching no other closed side (Ruling 32); top a driven `FlatSolid` at z 0.1 moving +x at U 0.01 m/s; mu 10 Pa s, rho 1000, no gravity; started at the linear profile (what 5 s from rest reaches within `exp(-49)`), dt 0.01, 10 steps | plate viscous force x `-mu A U / H = -0.04 N` (A = 0.04 m2), domain box `+0.04 N` | `1e-6` relative (the linear profile is exact on the grid) |
| `LiquidForce, RotatingCylinder_TorquePerLength` (A60; round shape since A74, 2026-11-15) | driven cylinder (contact `kCylinder`) axis z, R1 0.05 m, half height 0.06, spinning at 1 rad/s; domain `[-0.1, 0.1]^2 x [0, 0.1]` m; the outer square (side `2 R2`, R2 0.1: contact's cylinder is solid, no hollow outer cylinder) four fixed boxes 0.05 m thick beyond x and y = +-0.1, slip length 0; the domain box closed at the bottom and top only (the ends), slip length +infinity (Ruling 32); mu 1 Pa s, rho 1000, w 0.005, no gravity; start from the Taylor-Couette profile for R2 inside `r <= R2`, at rest in the corners; dt 0.01, 10 steps | turning push / dt, z, `-4 pi mu Omega R1^2 R2^2 / (R2^2 - R1^2) x 0.1 = -4.18879e-3 N m` (in 0.1 s the corners' disturbance spreads `Sqrt(nu t) = 0.01` m; the steady square lies between 3.590e-3 and 4.189e-3 N m) | 10 % (a bound, per Uhlmann's 5 to 10 %) |
| `LiquidForce, SettlingSphere_BalancesNetWeight` (A60; round shape since A74, 2026-11-15) | free sphere (contact `kSphere`) r 0.01 m, 1100 kg/m3 (mass 4.60767e-3 kg, inertia 1.84307e-7 kg m2) in 1000 kg/m3, mu 10, closed box 0.2 m, w 0.004, from rest, pose held (section 7 note), dt 0.002, 40 steps; mean over steps 20 to 40 | drag = the pressure push less the push of the hydrostatic field `1000 g (z_top - z)` at the equation cells (both summed in the test over the sphere's `FreeSolidPush` entries; the solved pressure holds the hydrostatic part, since gravity is in the velocity before pressure), plus the viscous push, z = net weight 4.1092e-3 N (pressure + viscous alone is the weight `m g` = 4.5202e-2 N); speed in `[U_Stokes / 1.4, U_Stokes]`, `U_Stokes` = 2.180e-3 m/s (the box sides slow it, Faxen about 0.79) | 2 % (a balance); bound |
| `SolveViscosityAndPressure, CouetteFullStick_LinearProfile` (A53) | `ShearChannelSettings` (`kSameSize`, n 16, ratio 1, top 1, dt 0.005, `u_x = z`), base box and plate slip length 0, the domain box +infinity, 10 steps | `u = U z / H` at every X face | `1e-6` relative |
| `SolveViscosityAndPressure, CouetteFreeSlip_PlugFlow` (A53) | the same channel, base box and plate slip length +infinity, plate at rest, liquid and inlet profile 0.01 m/s, 10 steps | 0.01 m/s at every X face; plate's viscous force 0 | `1e-9` relative; `1e-12` N |
| `SolveViscosityAndPressure, CouettePartialSlip_NavierProfile` (A53) | the channel, plate slip length `lambda = H = 1 m`, base box 0, profile `U z / (H + lambda)`, 10 steps | `u = U z / (H + lambda)`, `u(H) = U / 2` | `1e-6` relative (the coefficient `0.5 / sqrt(d (d + lambda))` makes the profile a discrete steady state; the rate form `0.5 / (d + lambda)` misses by about `8e-4`, decision 46) |
| `BuildRatePoints, NavierSlipForce_IsMuAUOverHPlusLambda` (A53, decision 46) | the channel n 4 (`w` 1/4), plate slip length 0, base box slip length `lambda = w`, the Navier profile `u_x = (z + lambda) / (1 + lambda)` (U 1, H 1), ends given at it (both arrays); forces summed in the test from `ReadRatePoints` | the slip term's force on each bottom X face `mu A U / (H + lambda)`, `A = w^2`; the net viscous force on every solved X face 0 | `1e-12` relative to `mu A U / (H + lambda)` |
| Edge rules, hand cases (decision 46) | `testing/edge_rules_reference.h` from contact's shapes and pressure's geometry only, and the case table `tests/viscosity/data/edge_rule_cases.txt` (plan Task 14a) | each case's classification of both faces, solid, `d`, coefficient and velocity as worked by hand; the build's equal on every edge of the scenes | exact |
| `BuildRatePoints, FittedPointsReadOnlyReadFaces` (owner W1, plan Task 17) | Task 14a's 100 grids (a box `0.3 w` off the planes included) and Task 17's channels | the faces each fitted point takes are among `ComputeReadFaces(scene, cell, axis)`, and every read face in its window is taken | exact |
| `SolveViscosityAndPressure, SlipLengthSpanWrongSizeOrNegative_IsBadInput` (A53) | one short; -1; NaN | `kBadInput`, outputs untouched | exact |
| `BuildViscosityBuffers, IntoRunMemory_HandsOutExactlyTheEstimate` (A58) | one-piece settings on the CPU; `RunMemory` of exactly `ComputeRunMemoryBytes(BuildViscosityMemoryEstimate(settings), counts, where)` for each `where` | `handed_out_bytes() == reserved_bytes()` | exact |
| `BuildViscosityBuffers, RunMemoryOneByteShort_IsOutOfMemory` (A58) | the same, one byte less, in every build (as pressure's `BuildPressureBuffers, RunMemoryOneByteShort_IsOutOfMemory`) | `kOutOfMemory`, magnitude the bytes of the piece that did not fit | exact |

The lifting tests of 5.7 are written with the module (A27: three; the snow and free-solid cases pass and are listed
above), each in its own task and with a comment naming the exclusion it lifts, against the target 5.7 states. A miss
lands the test known open (`DISABLED_<Name>_KnownOpen`, a `WILL_FAIL` ctest entry labelled `known_open`, a paragraph
with the measured numbers in `docs/known-open-physics.md`) and leaves the exclusion. They are the "visible excluded
capability" the programme asks for.

Moved to the solids group with guides (A59, decision 45): `SolveViscosityAndPressure,
AxisGuidedBox_ForbiddenComponentsExactlyZero`, `ComputeSolidBlockFactor, HingedBlock_IsJTransposeFullBlockJ`,
`SolveViscosityAndPressure, HingedPlank_EqualsProjectedFullBlock` (their setups and values as written on 2026-11-15,
in this file's history).

Deferred with the batched layout (decision 40): `ComputeViscosityBufferBytes, BatchedLayout_EntriesSplitByWhere`;
`BuildRatePoints, InBatches_SameRatePointsAsOnePiece`; `ComputeMomentumFromVelocity, InBatches_SameAsOnePiece`;
`ComputePowerLostToViscosity, InBatches_SameAsOnePiece`; `BuildRatePoints,
InBatchesTooManyRatePoints_IsBuffersTooSmall`; `SolveViscosityAndPressureInBatches,
LinearShearTwoViscosities_WithinToleranceOfOnePiece`; `SolveViscosityAndPressureInBatches,
SyrupAtRest_WithinTolerance`; `SolveViscosityAndPressureInBatches, FreeSurfaceStretchedLayer_WithinTolerance`;
`SolveViscosityAndPressureInBatches, ThreeCuts_IdenticalBytes`; `SolveViscosityAndPressureInBatches,
CancelBetweenBatches_OutputsUntouched`; `FailureInOneBatch_OutputsUntouched`; `SolveViscosityAndPressureInBatches,
SweepsPerInnerIteration`; `BuildViscosityBuffers, BatchedLayoutOnGpuWithoutAGpu_IsRunOnCallFailed` (`no_gpu`);
`SolveViscosityAndPressureInBatches, ViscousLiquidOnSpringyLayer_WithinToleranceOfOnePiece`,
`SealedGasAcrossBatches_WithinToleranceOfOnePiece`, `CoupledThreeCuts_IdenticalBytes`;
`SolveViscosityAndPressureInBatches, SpringyLayerDragged_WithinToleranceOfOnePiece`;
`CubeAcrossBatches_WithinToleranceOfOnePiece`.

Reference and proof pieces (decision 44): one exact Python reference for the fit only, `reference/viscosity/
fitted_change.py` (standard library `fractions`), its cases in `tests/viscosity/data/`, read by a C++ test. It pins
the choice of the four positions and the fit through them. The weights are one-line closed forms pinned by the
analytic tests. The whole joint system needs no exact reference, since the solve checks both of its equations on its
result (`CheckFlowImbalance` and the true error of the velocity solve). The coupled terms (A24 blob, A26 material
face, A27 free solid) get a small dense C++ reference instead, `testing/coupled_terms_reference.h`: the matrices
`M`, `E`, `W`, `D` of section 5 written out by hand for a scene of a few cells, built in the task that reviews the
derivations (decision 38) and compared with by the coupled tasks (symmetry, positivity, one solved step). The old Python 2D reference is not ported. No Lean
work: the module adds no merge or order rule.

The edge rules (decision 46) get a second reference, `testing/edge_rules_reference.h` (plan Task 14a), built from
contact's shapes, pressure's geometry and plain lists only, so that it precedes Task 26's records. Its interface:
`EdgeRuleScene {const grid::StaggeredGrid& staggered_grid; const pressure::GeometrySnapshot& geometry;
std::span<const EdgeRuleSolid> solids; std::span<const grid::FacePlaceIndex> near_face_places;}`, with `EdgeRuleSolid
{contact::Solid shape; double slip_length; bool is_free;}` (builder-neutral: `MakeEdgeRuleScene(const ViscousScene&)` of
Task 13's scenes, and `BuildRandomGridEdgeRuleScene` of Task 14a for its random grids, whose geometry comes from
distance functions through pressure's `BuildEquationSceneArrays` with the box as `contact::Solid`; `is_free` marks the
free solids, `near_face_places` the near material faces). Both builders return an owning `EdgeRuleSceneData` (vectors
of solids and near face places) of which the scene is a view, so the spans stay valid while the caller keeps the data;
`MakeEdgeRuleScene` reads `is_free` from the scene's free-solid records (a driven plate is moving, not free);
`FaceClass {kSolved, kSolidFlowFace, kMissingNoPlace, kMissingNearMaterial, kMissingInFreeSolid, kMissingNotRead}`
((m1) to (m4) in the order of step 3); `EdgeRuleResult {FaceClass face_class[2]; int solid_index; double
stick_distance; double coefficient; Vec3 velocity;}` for one derivative of one edge (`solid_index` -1: rule (b) or
no solid, with `stick_distance` 0, `coefficient` 0 and `velocity` zero); `RateEdge {grid::CellId lowest_cell; Axis
edge_axis; int corner_number;}` (the edge, as the build makes it once: the lowest touching `CellId`, the axis the edge
runs along, the corner 0 to 3 of that cell's face pair) and the derivative an `Axis` (the differentiated one, not
`edge_axis`), both types of Task 14a; `absl::StatusOr<EdgeRuleResult> ComputeEdgeRuleResult(scene, edge, derivative)`
(the build's own status where the build fails: `kLiquidAtEdgeNotConnected`, `kNoFacePairForShear`);
`ComputeReadFaces(scene, cell, axis)` (the faces a fitted point may read); `CheckEdgeRules(scene, build_result_of)`,
which calls the callable `(RateEdge, Axis) -> EdgeRuleResult` on every same-size edge with a rate point and returns an
`absl::Status` naming the first disagreement (edge, derivative, both results); classes, solid index and
`stick_distance` equal, `coefficient` and `velocity` within 1e-14 relative. Task 17 has its own check of the fits:
the faces each fitted point takes are among `ComputeReadFaces(scene, cell, axis)` and every read face in its window is
taken (owner W1). Plan Task 16 adapts its rule M and rule (a) steps to the callable; Task 27 maps its
`FreeSolidForViscousSolve::solid_entry` and `ViscousMaterialFace` places to `is_free` and `near_face_places`.

Comparison with `main` (supporting evidence only): read the values that `main`'s own tests
`ExpectPlanarExtensionTraction` and `ExpectMovingWallCouetteTraction` expect (`git show main:<path>`, never built or
checked out), rotate with the Foundation quarter turn (old Y becomes new Z), and assert them here by position. Valid on the same-size
fixtures only, where the method is unchanged apart from the solid rule; the mixed-size path differs by design.

GPU (label `gpu`, listed for the owner's run): every test above within the section 6 tolerance; repeat-run
test demanding identical bytes for rate points, velocity and pressure over two runs of the two-viscosity shear
case; a test that the list by face lists the same pairs as the list by rate point; the syrup sizing of decision 6 at
2.5 mm and at 1.25 mm with a 5 ms step (prints outer and inner iterations, seconds and bytes per outer iteration;
section 6 gives the bound for the inner count). In the container without a GPU
(label `no_gpu`): everything in `deformation_rate.h`, the full CPU path, `ToMessage` and `ToName`.


## 8. Method paper section

Labels (A24 adds `<sec-viscosity-coupled>`): `<sec-viscosity>`, `<eq:deformation-rate>`, `<eq:viscosity-equations>`, `<sec-viscosity-rate-points>`,
`<sec-viscosity-solids>`, `<sec-viscosity-surface>`, `<sec-viscosity-solve>`, `<sec-viscosity-exclusions>`,
`<fig-viscosity-rate-points>`, `<fig-viscosity-size-change>`, `<fig-viscosity-two-passes>`,
`<proc-build-rate-points>`, `<proc-solve-viscosity-and-pressure>`.

Outline: 1 why drag needs the whole deformation rate and not three separate smoothings (rotation must lose
nothing); 2 the equations and their units; 3 where the rate points sit and what they weigh; 4 solids; 5 the
liquid surface and changes of viscosity; 6 the two loops; 6a (A24) blocking materials and sealed gas in the joint
solve, with the derivations of the A24, A26 and A27 terms written out (decision 38); 7 what is excluded, the
test that lifts each and its target. NEW (A53, A57, A60): 6b the slip length as a solid surface displaced by `lambda` (Navier), and the force on every solid read from the solve's own terms (momentum exchange,
Uhlmann 2005); 8 (label `<sec-viscosity-advice>`) when viscosity is not visible: the derivation of 5.8, stated in
the paper in these words: "The smoothing figure `nu_num = (1 - alpha) h^2 / (4 dt)` is this project's derivation from
the filter analysis of Hammerquist and Nairn (2017), not a published value", with the step from `sinc^6` to the
diffusion step written out, its assumptions (uniform particles of equal mass within a cell, eight per cell sized to
it, A65; `h` the smallest cell width; quadratic weights) and why the ratio
is a lower bound; then the four-cell decay over the run and the Reynolds number, and the note that viscosity 0 also
switches the liquid from sticking to slipping.

Figures: `<fig-viscosity-rate-points>` one cell in the XZ plane with its stretch points at the centre, edge
rate points at the corners, the four faces each reads, and the liquid quarter each weighs.
`<fig-viscosity-size-change>` a big cell beside two small cells: which quarters keep edge points, which join
a fitted point, and the four face positions the fit picks. `<fig-viscosity-two-passes>` the point pass and
the face pass as two gathers, with the fixed order marked.

Pseudocode: `<proc-build-rate-points>` (steps 1 to 5) and `<proc-solve-viscosity-and-pressure>` (steps 6 to 12),
numbered as in section 5 and in the code. After it, one sentence: the batched form is deferred (decision 40), and the
order by block keeps it equal in bytes when it is built. Guided free solids (A59) are written with the solids group.

Sources, by number in the old reference list: [8] Batty and Bridson 2008 (volume-weighted rate points, free
surface); [9] Larionov, Batty, Bridson 2017 (pressure and viscosity together); [21] Batty, Bertails, Bridson
2007 (open areas shared with pressure).

## 9. Vocabulary

| Old name on `main` | New name | Source |
|---|---|---|
| Viscosity stage; `ApplyViscosity` (this design's draft) | `SolveViscosityAndPressure`, function and step stage | owner A6 |
| `MacStrainRow3D`, strain row; "sample" (this design's draft, `DeformationRateSample`, `SampleKind`, `BuildViscositySamples`) | `DeformationRatePoint`, `RatePointKind`, `BuildRatePoints`, "rate point": one stem, `RatePoint`, in every public name | `deformation_rate`, `stretch`, `shear` owner A4; the type name decision 2 |
| normal strain, shear strain | `kStretch`, `kEdgeShear`, `kFittedShear` | NEW |
| `MacStrainTerm3D`, `face_slot`, `coefficient` | `FaceCoefficient`, `FacePlaceIndex`, `coefficient` | NEW; `index` DECIDED, O8 comment kept |
| `quadrature_weight`; `sample_weight` (DECIDED earlier) | `point_weight` | owner, 2026-12-21 (decision 42); the glossary entry changes with the code |
| `prescribed_strain` | `rate_from_solids` | NEW; `prescribed` banned |
| `dynamic_viscosity` | `viscosity` (Pa s; comment: papers, dynamic viscosity) | NEW |
| `HarmonicEdgeViscosity`, `CutShearWeight` | `ComputeShearWeight` | NEW |
| `liquid_octant_volumes` | `filled_volume_in_cell_eighth` | DECIDED word |
| `wet_volume`, `fluid_volume` | `filled_volume`; `open_volume` for the part not blocked by solid | NEW, VERIFIED by reading `liquid_adaptive_step_3d.cc:305-307` |
| `wet_open_centroid_m`, `wet_solid_centroid_m`, `world_anchor` | `liquid_covered_open_centre`, `liquid_covered_solid_centre`, `position` | DECIDED word `liquid_covered` |
| `wall_velocity`, `wall_normal_velocity`, `prescribed_wall_flux` | `SolidVelocitySample`, `solid_normal_velocity`, `solid_volume_rate` | DECIDED |
| `face_inertias` | `face_inertia` | pressure's (`ComputeFaceInertia`); this design first wrote `face_mass` |
| `FitFaceGradient`, `FaceGradient` | `ComputeFittedChange`, `FittedChange` | NEW; echoes `fitted_velocity_change` |
| `max_residual`, `max_momentum_residual` | `largest_momentum_error` | NEW; `residual` banned |
| `cell_constraint_defects`, `constraint_residual_l2` | `flow_imbalance` (in `pressure::FlowImbalanceReport`) | DECIDED |
| `compliance`, gauge cells | `squeeze_allowance`; sealed blobs and `pressure_offset` (pressure pins no cell) | DECIDED |
| `predicted_normal_velocity` | `velocity_before_pressure` | DECIDED; VERIFIED: it is after forces, before the solve (`liquid_substep_3d_cpu.cc:800`) |
| `previous_pressure` | `carried_pressure`, `ComputeStartPressure` (pressure's) | VERIFIED: last committed step's pressure, not "before forces" |
| owner (of an edge's strain entry, of a face's place) | not used; "the touching cell with the lowest `CellId`" | `owner` is Open (O5); avoided |
| `MacViscousVelocityBlockOptions3D`, `MacPressureSolverOptions3D` | `ViscositySettings` | DECIDED suffix |
| `MacViscousPressureProjection3D` | `ViscosityResult` | DECIDED suffix |
| `ViscosityWorkspace`, `VelocityBlockScratch3D` | `ViscosityBuffers` | DECIDED word |
| (replaced 2026-11-14) `SumScratch`, `OrderScratch`, `sum_scratch`, `order_scratch`, "scratch" | `SumBuffers`, `OrderBuffers`, `sum_buffers`, `order_buffers`, "working buffers" | A31 |
| traction | surface force per area (in test names and comments) | decision 2 |
| status codes with empty messages | `ViscosityError`, `ViscosityFailure`, `ToMessage`, `ToName` | owner A2, A13; `ToName` stable code |
| snow or sand exclusion (`kSnowOrSandNotSupported` in this design's draft) | `kSnowNotSupported`, then removed (A24) | owner A9, A24 |
| (none) | `SolvedCouplingArrays` (replaced on 2026-12-21 by `pressure::SolvedArrays` and `ViscousCouplingArrays`, decision 39), `max_sealed_gas_blobs`, `ComputeViscousEffectPerStep`, `kSmallestVisibleViscousEffectPerStep` ("viscous effect per step"; papers: diffusion number) | NEW (A24, A25); the constant removed (A57) |
| (none) | `kNegligibleViscosityRatio`, `kSmallestVisibleWavelengthInCells`, `kNegligibleViscousChange`, `ComputeViscosityToSmoothingRatio` ("viscosity to transfer smoothing ratio"), `ComputeFourCellFeatureChange`, `ComputeReynoldsNumber` | NEW (A57) |
| (none) | `max_solids`, `viscous_push_on_solids` ("viscous push": N s on a solid; never "impulse"), "solid point coefficients" | NEW (A60) |
| (none) | `solid_slip_length` ("slip length", m; papers: Navier slip length) | NEW (A53) |
| (none) | "generalized velocities" `q` of a guided free solid, "allowed motions" | A59, moved to the solids group (decision 45) |
| (none) | `RatePointInputs`, `RatePointsSnapshot`, `ReadRatePoints`, `kMaxFacesPerRatePoint`, `kMaxRatePointsPerCell`, "operator part", "joint part" | NEW (decisions 34, 42) |
| (none) | `ViscousMaterialFace` ("near material face", "near faces"; this design first wrote another word), `FreeSolidForViscousSolve`, `ViscousPushOnSolid`, `kNoBlockingFace` | NEW here (decision 38); design 08 first declared them in solids |
| (none) | `kWrongGridVersion`, `kWrongStageOrder`, `kSolveInBatchesNotSupported`, `kInternalFault`, `VelocitySolveSettings`, `ViscousCouplingArrays` | NEW (decisions 39, 40, 43) |
| (none) | `kSolidPlaneTolerance`, "crossed by a solid" (a cell; `cut cell` is banned, glossary `partly_filled_cell`), "read face", "missing face", "solid-flow face" (a closed face piece on a fixed or driven solid or the domain box, given at its solid flow; the glossary's `wall` is a cylinder's round side only), `NearbyFacePosition::sort_key`, `kSolidThroughCellsNotSupported`, `has_solid_through_cells`, `kThinSolidNotSupported`, `has_thin_solid_in_viscous_liquid` | NEW (decision 46) |

## 10. Not ported

- The 2D dense path and its certificate: `ViscousStep`, `MacStrainExtents2D`, `AssembleMacStrain2D`,
  `ViscosityMode`, `ViscosityDiagnostics::spectral_bound`, `ViscosityWorkspace` (`viscosity.cc:197-760,
  1651-1719`). No explicit branch: the solve is always implicit.
- Exponent-separated products and every "representable" check (`viscosity.cc:36-55, 150-158, 180-195`;
  `mac_viscous_pressure_3d.cc:104-131`); `CompensatedSum`. One finite check replaces them.
- The one-thread GPU solve and its per-call allocation (`native/cuda/viscosity_velocity_block_3d*`,
  `cuda_viscosity.h`).
- The six coupled-solve entry points and the velocity-solve callbacks (`mac_viscous_pressure_3d.h`),
  `RemapStrain`, `OwnProjection`, the old working-memory arena plumbing.
- `ProjectUniformViscosity` and `PrepareCutViscosityGeometry` (`liquid_substep_3d_cpu.cc:540-700`): their
  volumes come from the geometry snapshot, their edit of the normal entries is step 2.
- The whole-grid scan and allocation in `FitFaceGradient`; the single-viscosity limit of the mixed-size path.
- `normal_viscous_jump_tail_to_head` (always zero on `main`).
- `main`'s second acceptance limit (`2e-6 m3/s + 2e-6 x` the start total) and the zero-pressure first solve
  that measured that start total (Q27, recommended option).
- A velocity-response hook for `pressure::SolvePressure` (owner A5: pressure has none; this module runs the
  joint solve).
- Viscosity that depends on the deformation rate (the old paper's Herschel-Bulkley line); never implemented.
- `reference/src/fluidity_reference/viscosity.py`, `traction.py`, `reference/tests/test_m4_traction.py`,
  `proofs/Fluidity/Viscosity.lean` (reasons in section 7).
- Tests about aliasing, tiny masses and subnormal ranges in `native/tests/test_viscosity.cc` (lines 815-1180).

## 11. Decisions

1. **Who runs the solve that finds velocity and pressure together?** Stages 9 and 10 are separate names, but
   with viscosity they are one solve. Pressure is built before viscosity, so it cannot call this module.
   - A (recommended): `ApplyViscosity` does both and returns pressure's `FlowImbalanceReport` inside its result; the
     step skips `SolvePressure` when any ingredient has viscosity.
     `auto result = ApplyViscosity(inputs, settings, buffers, velocity_after_pressure, cell_pressure);`
   - B: `ApplyViscosity` only builds rate points; `SolvePressure` takes an optional velocity-solve hook that
     pressure declares and viscosity implements. `SolvePressure(inputs, &viscous_velocity_solve)`.
   - C: a third public function in a new place, `step::SolveViscosityAndPressure`.

   Decision: A, with the function renamed `viscosity::SolveViscosityAndPressure` and the step stage named after
   it (owner answers A5 and A6). Pressure has no `VelocityResponse` hook; `pressure::SolvePressure` is for
   scenes with no viscous ingredient and is not called in a scene with one.
2. **Words.** `strain` is Open (O6). Proposed: `deformation_rate` for the tensor, `stretch` and `shear` for
   its entries, `DeformationRatePoint` for one measured entry, `rate_from_solids` for the prescribed part,
   and "surface force per area" for traction (after the decided `internal_force_per_area`). Alternative for
   the type: `StretchAndShearPoint`. Recommendation: as proposed.

   Decision: as proposed. `deformation_rate`, `stretch` and `shear` are owner answer A4;
   `DeformationRatePoint`, `rate_from_solids` and "surface force per area" are the recommended option (owner's
   standing instruction, 2026-11-14).
3. **Does viscous liquid stick to solids?** `main` sticks on mixed-size grids and slides on same-size ones.
   - A (recommended): always sticks when viscosity is positive; no setting.
   - B: per solid, `enum class LiquidGrip { kSticks, kSlides }` in the solid's settings.

   Decision: A, always sticks, no setting (recommended option (owner's standing instruction, 2026-11-14);
   `owner-questions.md` Q28). **Replaced in part (A53, decision 27):** "no setting" no longer holds for fixed and
   driven solids and the domain box; sticking stays the default.
4. **Shear points near a size change.** Proposed: edge points wherever the cells around an edge share one
   size, fitted cell-centre rate points only for the quarters at a size change or an inclined solid. The
   alternative is `main`'s behaviour of fitted points for every cell of any mixed-size grid, which is simpler
   but throws away the edge rule that passes the two-viscosity tests. Recommendation: the split. Related:
   confirm that bulk viscous liquid may cross a size change from the first commit while the five cases of
   5.7 stay excluded.

   Decision: the split; bulk viscous liquid crosses a size change from the first commit and the five
   exclusions of 5.7 stay until their tests pass (recommended option (owner's standing instruction,
   2026-11-14); Q29).
5. **Divisor of the stretch points.** `main` divides by wet volume on mixed sizes and by `h` on same sizes.
   Proposed: `open_volume` (not blocked by solid), with the weight on `filled_volume`. This needs the pressure
   snapshot to store both volumes. If pressure keeps only `filled_volume`, surface cells lose the exact
   derivative. Recommendation: both volumes.

   Decision: both volumes; `CellGeometry::open_volume` and `filled_volume` are in pressure 3, and the cell
   eighths and liquid-covered centres come from pressure's `CellEighthGeometry` and `FacePieceCentre`
   (recommended option (owner's standing instruction, 2026-11-14); Q30, conflict C3 option A).
6. **Syrup reference scene.** Proposed: domain box 0.4 x 0.4 x 0.3 m; syrup of 10 Pa s, 1400 kg/m3, surface
   tension 0.08 N/m; a 2 cm stream at 0.3 m/s from 0.25 m onto the floor, 1 litre in total, then 10 s of
   settling; cells 1.25, 2.5 and 5 mm. It needs only the domain floor, so it runs before any exclusion is
   lifted. Adding a tilted plate would make the scene wait for `kInclinedSolidNotSupported`. Recommendation:
   floor only.

   Decision: floor only, as proposed (recommended option (owner's standing instruction, 2026-11-14); Q50).
7. **Fixed-tree reductions and `BuildGroupsByDestination` in `base/`.** They are needed identically by transfer,
   pressure and viscosity. Recommendation: `base/`, introduced by the first module that needs each.

   Decision: `base/`, added to Foundation before contact starts, as `shared-interface.md` section (a) and
   `changes-to-apply.md` list them (recommended option (owner's standing instruction, 2026-11-14); Q13, Q45).
   Replaced in part (A15): the solve's dots no longer use `ComputeTreeDot` over a whole buffer (decision 9).

Decisions taken after this design was first written (recorded in the viscosity and pressure plans and
`plan-decisions.md`):

8. **The joint solve runs in pieces when its buffers do not fit.** `ViscosityBufferSettings::max_loaded_blocks`;
   the batched layout keeps per-place, per-rate point and per-coefficient arrays in CPU memory and runs every pass in
   sweeps through `pressure::SolveBatches` (stacked widths `{kTouchingCells, kTouchingCells}`); no signature
   changes; batched agrees with one piece within the section 6 tolerances, each mode repeatable. Source: A15,
   with A17's principle. Replaces "the joint solve is never cut into batches", "not batched, runs once on the
   whole grid ... so a one-piece and a batched run give the same bytes" and the CPU fallback inside a GPU run.
   **Deferred whole (2026-12-21, decision 40):** not built in this module; `max_loaded_blocks > 0` fails
   `kSolveInBatchesNotSupported`.
9. **Rate point order and dot order by block, both modes.** Rate points by block, then `CellId`, kind, axis pair,
   quarter; dots and power lost by block partials then `math::TreeSum`. Source: A15. Replaces "rate points ordered by
   `CellId`" (former step 4; also the `plan-decisions.md` "Viscosity" entry "ascending `CellId` with
   `BuildStableOrder`") and `ComputeTreeDot` for the dots.
   **Kept (2026-12-21, decision 40):** in the one-piece form, at no cost, so a later batched form gives the same bytes.
10. **The joint solve rejects equations carrying the coupling terms.** **Replaced by decision 13 (A24).** Pressure's pieces return `kBadInput` for
    equations with blocking-material faces or sealed gas blobs; in a viscous scene sealed gas stays one step late
    (`SealedGasCoupling::kReadOneStepLate`). Source: A18 (pressure plan, `plan-decisions.md` "Coupling inside
    the pressure solve").
11. **Retired test.** "One piece and batched: byte-identical" is replaced by
    `ViscosityScene, RatePointsPerRange_SameBytesAsWholeGrid` (a local build) and the batched tests of section 7.
    Source: A15.
12. **Interface details of the plan:** `ViscosityInputs::pressure_buffers` (null is `kBadInput` in the solve);
    accepted means `CheckFlowImbalance` returns a report, `kNotConverged` means "not yet"; a face with
    `face_inertia == 0` is given (`velocity_before_pressure`); `max_cell_count` a multiple of 64 and
    `max_face_count == max_cell_count / 64 * 240`; a grid-version mismatch is `kBadInput` (**replaced 2026-12-21,
    decision 43:** `kWrongGridVersion`). Three exclusions
    (inclined solid, driven solid cutting cells, size change) are lifted in the plan's own tasks, each with the
    fallback "if the lifting test fails, commit it as known-open and keep the exclusion"; free solid and snow
    stay excluded as known-open tests. Source: plan decision, 2026-11-14. Replaced in part (A24): snow is not
    excluded; only the free solid stays as a known-open test (decision 14).
13. **The joint solve carries blocking-material faces and sealed gas blobs.** Replaced in part by decision 18 (A26: material faces are velocity unknowns, the liquid sticks). Material faces eliminated exactly
    into the volume balance (unscaled `g_k` on the diagonal), each sealed gas blob one more unknown of the outer loop
    (not eliminated), outputs in `SolvedCouplingArrays` (since 2026-12-21 `pressure::SolvedArrays` and `ViscousCouplingArrays`, decision
    39); method in section 5 "Coupled terms". Decision: as stated.
    Source: owner answer A24; `plan-decisions.md` "Viscous liquids with blocking materials and sealed gas (A24)"; the
    choice to keep the blob unknown and the viscous condition at a material face are plan decisions closest to the
    pressure coupling (A18).
14. **Exclusions after A24.** Replaced in part by decision 19 (A27: the free solid is lifted). Decision: `kSnowNotSupported` and `has_snow` are removed (snow's inertia now enters the
    solve); `kFreeSolidNotSupported` stays (the free solid's velocity would be an unknown of the viscous velocity
    solve, not covered by A24); no springy-solid exclusion (owner chose option C of reconcile item 4). Source: owner
    answer A24 and the owner's choice of option C.
15. **What counts as viscous.** Decision: a liquid ingredient is viscous exactly when its viscosity is above 0; the
    step chooses stage 11 or 12 once per run; the water preset has viscosity 0. Source: owner answer A25.
16. **The viscous effect per step.** **Replaced in part (A57, decision 24):** the constant and its note are removed;
    `ComputeViscousEffectPerStep` stays. Decision: `ComputeViscousEffectPerStep` and
    `kSmallestVisibleViscousEffectPerStep = 2.5e-4` here; the step's planner computes it per liquid at the smallest
    cell and the largest step, and I/O prints it with a note below the constant. Source: owner answer A25;
    `plan-decisions.md` A25 section (the constant awaits the owner's confirmation).
17. **Copy report reset through the buffers.** Decision: `void ResetSolveCopyReport(ViscosityBuffers&)`
    (`FindSolveBatches` stays const); test `ResetSolveCopyReport, BatchedViscosityBuffers_ReportZeroAfterReset`.
    Source: `plan-decisions.md`, Reconcile pass item 3. **Deferred with the batched layout (2026-12-21, decision 40):** `FindSolveBatches`,
    `ReadSolveCopyReport` and `ResetSolveCopyReport` are not declared.
18. **A viscous liquid sticks to blocking materials (A26).** Decision: each blocking set's near faces (within
    `kFitReach` widths of a liquid cell centre) are velocity unknowns with their face mass, the blocked-area pressure
    term and the viscous traction; stick by rule (a) at the true distance with the material's face unknown; nothing
    eliminated; the rest of the material keeps its `CollideSolids` velocity this step. Source: owner answer A26;
    `plan-decisions.md` "A viscous liquid sticks, and free solids in the viscous solve (A26, A27)"; the near faces, the
    true-distance rule, the larger face mass at a shared face are plan decisions (closest to A18 and rule (a)).
    **Amended 2026-12-21 (decision 46):** the stick distance is `h / 2`, the material's surface taken on the face
    plane (the operator part has no material distance); a material surface off the face planes is Open.
19. **Free solids in the joint solve (A27).** Decision: six unknowns per free solid, its mass and inertia at the
    start pose, the `FreeSolidPush` pressure part, stick through `R xi`, per-group sums, an exact 6 x 6 block in the
    inner preconditioner; no exclusion by material remains (`kFreeSolidNotSupported` removed). Source: owner answer
    A27; `plan-decisions.md` A26/A27 section. **Replaced in part (A59, decision 25):** "six unknowns per free solid"
    and "an exact 6 x 6 block" become m generalized velocities and the m x m block. **Restored (2026-12-21, decision 45):** six
    unknowns per free solid and the 6 x 6 block, while guides wait for the solids group.
20. **Snow not a target of the checks against measurement.** Decision: snow has no special case; liquid-on-snow is tested only at rest and
    in the step's five-material scene. Source: owner note, 2026-11-14.
21. **Working buffers, one form (A31).** `ViscosityBuffers` holds `SumBuffers sum_buffers` and `OrderBuffers
    order_buffers`; every base sum, order, prefix sum and grouping has one form, which takes them. "Working buffers"
    replaces the old word in prose. Source: owner answer A31 (2026-11-14).
22. **Processors of the arguments (A30).** Arrays and buffers passed together live on one processor: a documented
    precondition checked by a debug assertion. `ToViscosityFailure` maps no processor mismatch. Source: owner
    answer A30 (2026-11-14).
23. **Out of memory (reconcile item 25).** `ViscosityError::kOutOfMemory` (magnitude = bytes asked) is returned
    only by `BuildViscosityBuffers`; it replaces "a failed allocation is `kRunOnCallFailed`". `ToViscosityFailure`
    maps `BufferError::kOutOfMemory` to it. Source: reconcile-todo item 25 (2026-11-14). **Amended (decisions 28,
    29):** the value now stands last, and `BufferError::kRunMemoryTooSmall` maps to it as well. **Amended 2026-12-21
    (decision 43):** a joint solve on the GPU also returns it when a pressure piece cannot allocate its one-entry
    failure record (pressure ledger Ruling 12).
24. **Viscosity advice (A57).** Decision: `kSmallestVisibleViscousEffectPerStep` and its test are removed;
    `viscosity_advice.h` (CPU only) holds `kNegligibleViscosityRatio = 0.1`, `kSmallestVisibleWavelengthInCells = 4`,
    `kNegligibleViscousChange = 0.01`, `ComputeViscosityToSmoothingRatio` (`4 N / (1 - own_motion_kept)`, empty
    at `own_motion_kept = 1`), `ComputeFourCellFeatureChange` (`-expm1(-pi^2 D / 4)`) and `ComputeReynoldsNumber`
    (`U L / nu`, `U = sqrt(2 g L)`); the step's planner advises 0 when the ratio is below 0.1 or the change
    below 0.01; the method paper states that the smoothing formula is this project's derivation from the XPIC filter
    analysis, with the derivation (5.8). Plan decisions: the preconditions by assertion;
    the test of the threshold computes `D` in the test.
    Source: owner answer A57; `plan-decisions.md` "Owner answers A40-A64 applied" item 4.
25. **Guided free solids in generalized velocities (A59).** Decision: each free solid's unknowns are the m
    generalized velocities of its `solids::AllowedMotions`; block `J^T (M + dt R^T E_s^T W E_s R) J` (m x m, Cholesky),
    per-rate point coefficients `R J`; six entries per solid kept. **Replaces** decision 19's "six unknowns per free
    solid" and the plan's "a component forbidden by the guide is held at its value before pressure (an identity matrix
    row and column)" (viscosity Task 15c) and solids' "a motion a guide forbids keeps its value after the solve" (solids
    Task 23c). Plan decisions: the hinged-plank test is posed where the projection is exact (a hinge at the plank's
    centre in a mirror-symmetric scene), because at an off-centre hinge the added mass couples the hinge's turn to the
    forbidden motions at first order, which no step size removes. Source: owner answer A59; `plan-decisions.md` "Owner
    answers A40-A64 applied" item 5; `literature-practice.md` topic 3.
    **Moved to the solids group (2026-12-21, decision 45):** not built here; pressure has no guide either (pressure
    ledger Ruling 9).
26. **Force of the liquid on every solid (A60).** Decision: the solid coefficients `R` are stored beside every rate
    point that reads a solid of any motion kind (entry "viscosity: solid point coefficients", 52 B per solid point);
    `ViscosityResult::viscous_push_on_solids` gives `-dt R^T E_s^T W (E x + g)` per solid (block partials, then
    `math::TreeSum`); `ViscosityBufferSettings::max_solids`; solids turns it into `LiquidForceOnSolid`. Plan decisions:
    the result is a span into a CPU array of the buffers; the stored entry is parallel to the rate points (no rate point
    index stored); the "sphere" test is a cube of equal volume (free solids are boxes); the rotating-cylinder test waits
    for a cylinder shape (Open). (Both replaced by decision 33, A74.) Source: owner answer A60; `plan-decisions.md`
    "Owner answers A40-A64 applied" item 6; `literature-practice.md` topic 4.
    **Amended 2026-12-21 (decision 38):** `ViscousPushOnSolid` is declared here, in `viscous_solid_types.h`, not in
    solids.
27. **Slip length on fixed and driven solids (A53).** Decision: `RatePointInputs::solid_slip_length` (m, from
    `solids::SolidSettings::slip_length`); rule (a) uses `d + lambda`, so `mu / d` becomes `mu / (d + lambda)` (0 at
    +infinity); free solids and blocking materials always stick. Source: owner answer A53; `plan-decisions.md` "Owner
    answers A40-A64 applied" item 7. **Amended 2026-12-21 (decision 46, owner W2):** the coefficient is `0.5 / sqrt(d
    (d + lambda))`, so the force is `mu A (u_P - v) / (d + lambda)`; the rate form `0.5 / (d + lambda)` was low by
    `d / (d + lambda)`.
28. **Buffers from the run's reserved memory (A58).** Decision: `BuildViscosityBuffers(settings, RunMemory&
    run_memory, RunMemory& cpu_run_memory)`: `kRunOn` entries are pieces of `run_memory`, `kCpu` entries of
    `cpu_run_memory` (the same object in a CPU run); one estimate entry per array; estimate test
    `BuildViscosityBuffers, IntoRunMemory_HandsOutExactlyTheEstimate`. Plan decision: two `RunMemory` parameters,
    because the batched layout builds on both processors (the same-day correction of item 3: "a builder that builds
    on both processors takes `RunMemory& run_memory, RunMemory& cpu_run_memory` as its last two parameters"). Source:
    owner answer A58; `plan-decisions.md` "Owner answers A40-A64 applied" item 3. **Amended 2026-12-21 (decision 40):** with the
    batched layout deferred, the only `kCpu` entry is the CPU copy of the push on solids; the two parameters stay.
29. **`kOutOfMemory` last (reconcile item 31).** Decision: `ViscosityError::kOutOfMemory` moves to the end (15
    values; the values after its old place shift by one, accepted), returned only by `BuildViscosityBuffers`; the enum
    and `ToName` tests follow; each lifting task keeps it last. **Amended 2026-12-21 (decision 43):** 19 values,
    `kInternalFault` and `kOutOfMemory` the last two; 20 with `kThinSolidNotSupported` (decision 46). Source:
    `plan-decisions.md` "Owner answers
    A40-A64 applied" item 11.
30. **No grid-only region (A64).** Decision: section 4's `ApplyGridOnlyRegionToGrid` input is not in the first
    version; every liquid cell holds particles, so `CellsFromParticles` carries every ingredient volume. Source: owner
    answer A64; `plan-decisions.md` "Owner answers A40-A64 applied" item 1.

31. **Particle size follows the cell (A65).** Every liquid cell holds about eight particles of its own size: a
    particle's `size_level` is its cell's size level, its rest volume `(w/2)³`, so a cell k size levels coarser than the smallest holds 8 particles each
    of `8^k` times the smallest particle's volume. Decision: the advice of 5.8 keeps `h` = the smallest cell width;
    its "uniform particles of equal mass" holds within each cell (wording changed in 5.8 and section 8). The viscous
    solve reads cell values only, so nothing else changes. Source: owner answer A65; `plan-decisions.md` "Owner
    answers A65–A68 applied", A65.
32. **Other answers of the A65–A68 pass.** A66: the start grid comes from `step::BuildStartCells`; the solve sees a
    grid version like any other. A67: drifted particles change only particle arrays. A68: a column cut would cut the
    joint solve's loaded pieces into columns (as pressure's `SolveBatches`, later); no task now. Source:
    `plan-decisions.md` A66, A67, A68.
33. **Round solids (A74).** Contact now has `kSphere` and `kCylinder` (true signed distance, normal, surface velocity
    with the full spin). Decision: the force tests use them: `LiquidForce, RotatingCylinder_TorquePerLength` (a driven
    cylinder spinning about its axis; the outer square of side `2 R2` is made of fixed boxes, because contact's
    cylinder is solid; started from the Taylor-Couette profile, 10 steps, 10 % of 4.18879e-3 N m) and
    `LiquidForce, SettlingSphere_BalancesNetWeight` (free sphere r 0.01 m, inertia `0.4 m r^2`; net weight 4.1092e-3
    N within 2 %, speed in `[U_Stokes / 1.4, U_Stokes]`). Neither is known-open by itself; **amended 2026-12-21
    (Ruling 24):** both need the inclined lift's fitted points and follow it, so a missed inclined lift lands them
    known open too. The solve reads round solids through contact's functions, so nothing else in this design
    changes. **Amended 2026-12-21 (decision 41):** a round solid sets `has_inclined_solid`, so the step rejects these scenes until the inclined lift passes; the tests call the
    solve directly and stay. **Amended 2026-12-21 (plan review 2):** the sphere's expected force subtracts the
    hydrostatic push (the solved pressure holds it, gravity being in the velocity before pressure): drag = pressure
    push less the push of `rho_f g (z_top - z)`, plus the viscous push, equals the net weight 4.1092e-3 N; pressure
    plus viscous alone is `m g` = 4.5202e-2 N. The outer square of the cylinder is four fixed boxes of slip length 0
    and the domain box gives only the ends, at +infinity (Ruling 32). With the pose held (Ruling 33) the turning cube
    stays axis-aligned and is not one of these tests. Source: owner answer A74; `plan-decisions.md`
    "Sphere and cylinder in contact (A74)".

Decisions of 2026-12-21 (pre-flight `2026-11-14-rebuild-06-viscosity-preflight.md` and cross-check
`2026-11-14-rebuild-06-viscosity-crosscheck.md` beside the plan; owner's answers and coordinator rulings of that date):

34. **Two parts inside viscosity (owner, cross-check O1 A).** Decision: the operator part (rate points, both passes,
    the velocity solve, the push on solids, the power lost) includes from pressure only `geometry_snapshot.h`,
    `geometry_types.h` and `viscosity_geometry.h`; the joint part (`solve_viscosity_and_pressure.*`,
    `pressure_failure_mapping.h`) alone includes pressure's equations, buffers, solve pieces, `pressure_solve.h` and
    `pressure_error.h`. The rule `viscosity-pressure-include` of `tools/check_rules.py`, with its test, checks it for
    the folder's files but tests and `testing/`. No neutral folder (145 pressure files would change for names only).
    No pass, copy or byte is added. Plan decision: the failure maps split in two (`failure_mapping.h` for
    `BufferError`, `GridFailure` and `RunOnError`, operator part; `pressure_failure_mapping.h`, joint part), so the
    operator part can map its own failures. Viscosity calls no transfer function, so no transfer failure is mapped.
35. **The stretch points from the geometry.** Decision: one stretch point per axis for each cell of the range with
    `filled_volume > 0`. Source: cross-check 4.4, the one point to settle for decision 34. **Revised 2026-12-21 (plan
    review 1 C1, coordinator Ruling 17 revised):** no check of an equation per stretch point. A surface cell whose
    centre lies in air holds liquid and has no equation, so such a check would fail every free surface; the liquid in
    it keeps its drag, and the invariant "stretch points match pressure" is stated for cells with an equation only.
36. **The outer direction (owner, cross-check O4 A).** Decision: the diagonal direction of step 11, as the proof of
    concept; no pressure ladder; every scene test prints the outer and inner counts, and a better direction is chosen
    later on those numbers. The pre-flight's pressure task for P43-m2 is dropped; P43-m2 stays parked. Design 05's
    sentence on the scaled ladder (05:1699-1700) does not hold until then.
37. **Joint solve only (owner, cross-check O2 A).** Decision: owner answers A5 and A6 stand. A split step is faster by
    about the outer count but wrong within about `sqrt(nu dt)` (6 mm for syrup at 5 ms) of every surface and solid,
    and fails the surface tests of section 7. With decision 34 a split stays possible later as a sequence of calls.
38. **The records of solids beside a viscous liquid (owner, cross-check O3 A).** Decision: viscosity declares three
    lean records in `viscous_solid_types.h` (`ViscousMaterialFace`, `FreeSolidForViscousSolve`, `ViscousPushOnSolid`)
    and takes the slip length as a span of doubles; the free solids' motion before pressure and the face inertia come
    from the equations (one source for each value; a material face that repeats a blocking face's values must match
    them). Design 08 is turned round: solids includes this header later and converts into these records. A26, A27,
    A53 and A60 stay in this module, tested with hand-built inputs. The independent review of the A24, A26 and A27
    derivations (reconcile-todo item 23) is a definition task placed before the coupled tasks: it writes the
    derivations out in the paper and lands a small dense C++ reference of the coupled terms
    (`testing/coupled_terms_reference.h`) that the coupled tasks compare with. Plan decision: the free solid record
    names its `contact::Solid` (`solid_entry`), which the stick rule needs.
39. **Outputs (owner Q5 A, cross-check).** Decision: `SolveViscosityAndPressure` writes `pressure::SolvedArrays` and
    sets its validity mark, plus `ViscousCouplingArrays` for the material face velocities and the free solid motion (six
    doubles each, V then Omega); the mark covers both. On any failure every array keeps its bytes and the mark is 0.
    `blocking_material_velocity_after_pressure` holds the solved velocity of the material face pointing at each
    blocking face. The real gain is the mark (no transfer or step reader needs a copy either way). One comment-only
    pressure task comes first: `SolvedArrays` and `SolveSettings` say that the joint solve writes and reads them and
    what the material velocity means there.
40. **The batched layout deferred whole (owner Q4 A and O7 A).** Decision: nothing of the batched layout is built;
    `BuildViscosityBuffers` fails the new `kSolveInBatchesNotSupported` for `max_loaded_blocks > 0`, listed with the
    exclusions and in `docs/known-open-physics.md`. Decision 9's block order and block-partial dots stay.
41. **The exclusion lifts (owner Q7 A and O5 A).** Decision: each lift is its own task, the inclined solid first, then
    the driven solid, then the size change; targets 5 % for the driven plate, 10 % for the tilted plates and the size
    change; a miss leaves the exclusion, lands the test known open with the measured numbers, and the module goes on.
    The flags of 5.7: every free solid and every round solid sets `has_inclined_solid`. **Amended (decision 46):** the
    driven-solid exclusion becomes `kSolidThroughCellsNotSupported` for fixed and driven solids, with three plates at
    5 %; `kThinSolidNotSupported` is added and not lifted here.
42. **Rate points (owner O6 A, coordinator Q1).** Decision: "samples" become "rate points", with one stem, `RatePoint`,
    in every public name (`DeformationRatePoint`, `RatePointKind`, `BuildRatePoints`, `RatePointsSnapshot`,
    `ReadRatePoints`, `kMaxFacesPerRatePoint`); `sample_weight` becomes `point_weight`, and the glossary entry changes
    in the task that adds it to the code. `contact::SolidVelocitySample` keeps its name.
43. **Errors (coordinator Q8, cross-check).** Decision: `kWrongGridVersion`, `kWrongStageOrder` and `kInternalFault`
    are added (19 values, order of section 3; 20 with decision 46's `kThinSolidNotSupported`); `ViscosityFailure`
    takes `PressureFailure`'s five fields and 32-byte layout; `ToViscosityFailure(PressureFailure)` is total (table
    of section 3); every marked input is checked.
44. **One exact reference, for the fit (coordinator Q6).** Decision: `reference/viscosity/fitted_change.py`, standard
    library `fractions`, cases in `tests/viscosity/data/`; the fit is exact through four positions, and the reference
    pins the choice of the four, a tie and a nearly dependent set included.
45. **Six free motions (coordinator Q3).** Decision: a free solid has its six free motions, as in pressure; A59
    (guided solids) moves to the solids group, which adds guides to pressure and viscosity together. The step rejects
    a guided free solid in a viscous scene until then.
46. **The solid a rate point reads at a solid (owner W1 to W6, 2026-12-21; wall-rules investigation; plan reviews 3 to
    5).** Supersedes coordinator Rulings 37 and 44 and this decision's earlier text (the deepest solid from `F`, `d =
    max(h / 2 + s_Q, 0.05 h)`). `main` was read first. Its production edge path adds no shear entry at a solid
    (`main:viscosity.cc:965-1194`); its test-only wall entry (`main:viscosity.cc:1290-1327`) is told the wall, axis and
    side by the caller (`main:native/tests/mac_viscous_traction_cases.h:245-260`) and uses the fixed distance `h / 2`.
    Its fit adds the centre of the wet blocked area of each face piece at the scene's one wall velocity
    (`main:liquid_adaptive_step_3d.cc:200-215, 279-302`; `main:graded_liquid_boundary_geometry_3d.cc:278-341`), with
    one solid per scene (`main:liquid_adaptive_step_3d.cc:449-456`). So `main` has no rule for choosing among several
    solids, no slip length, and no per-cell solid point: every rule here is new method, not a port. Decision (option D):
    - The edge rule holds at solid planes on the cell face planes only. A cell crossed by a solid (`kSolidPlaneTolerance`,
      D5 step 3, read from pressure's geometry) gives fitted points, as an inclined solid does.
    - Rule M: read faces (solved, or solid-flow faces given at their solid flow `solid_volume_rate / area`) and missing
      faces (m1) to (m4); no (m5) and no lower bound on `d`.
    - Rule (a): the solid with a face on the face plane between `P` and `F`, the plane and the extent tested with
      `kSolidPlaneTolerance x h`, the lower index on a tie; `d = h / 2`; coefficient `0.5 / sqrt(d (d + lambda))`.
      The material stick (m2) also at `h / 2`.
    - The fitted solid point: the nearest solid of finite slip length seen from the covered centre within one cell
      width, its surface point moved `lambda` into it, sorted by the surface point.
    - Fixed and driven solids off the cell planes are rejected by one flag and one error,
      `kSolidThroughCellsNotSupported`, until plan Task 38's lift meets 5 % on its three plates through fitted points;
      a miss records the numbers known open and keeps them rejected.
    - A plate or box thinner than a cell with viscous liquid on both sides has its own exclusion,
      `kThinSolidNotSupported`, known open.
    - The exact rule for solid planes off the cell planes is later work with its own definition task, after the solids
      module (Open).
    Why: five plan reviews each found a new case in the rule for solid planes off the cell planes, and the investigation found
    five more (the half-cell offset, round-off at the hit point, a sliding layer beside the solid, the slip force, the
    sort of the solid point). Their cause is that three tests decide one fact there: pressure's open area, a point
    query and the liquid volume. On the cell planes the three agree, and the rule is `main`'s test-only row made
    production. The searches from `P`, `Q` or `F` by distance are rejected (ties with a closed domain side at channel
    corners and x ends, a box edge, overlapping solids). Cost if wrong: rule M, rule (a) and the fitted solid point
    change in `rate_point_steps.h`, their units (plan Tasks 16, 17, 27) and the reference of plan Task 14a.
47. **Given faces on a closed side (coordinator Ruling 43, plan review 4).** Decision: a face given at a profile on a
    closed domain side gets it in `velocity_before_pressure` and in the geometry's `solid_normal_velocity`
    (`pressure/liquid_surface.h:118`), as `main`'s fixture (`main:native/tests/mac_viscous_traction_cases.h:235-236`);
    the code has no open grid side with a given velocity (an open grid edge is air). Every channel scene of section 7
    and of the plan states it ("both arrays"). Why: given in one array only, the flow imbalance and the stretch points
    see a closed end and the joint solve makes a return flow.

**Changed on 2026-12-21** (no decision id renumbered): paths under `src/fluidity/viscosity/` and `tests/viscosity/`;
"samples" renamed "rate points" everywhere and the words of the plan's list removed; section 3 split by stage and into two parts, with `ViscosityFailure` in pressure's shape, the total pressure failure map, `RatePointInputs`,
`ViscosityInputs` without equations in the operator part, the output signature with `pressure::SolvedArrays`,
`viscous_solid_types.h`, `kSolveInBatchesNotSupported`, `VelocitySolveSettings`; section 4 turned round for solids,
the ladder sentence, `kMaxNearbyFaces` 216 and the 888-byte list; section 5 the stretch point set, the sign of the
invariant and the source of `solid_volume_rate`, step 11's direction, step 12's outputs, A59 and the batched form
marked as not built here; 5.7 targets, order and flags; section 6 the memory figure (1.09 GB), the check of the
inner limit at 1.25 mm and 5 ms, the stack entry, the status record; section 7 the sign test, the new error and
mark tests, the reference, the lists of moved and deferred tests, scenes marked "later", the comparison by reading
`main`'s expected values; section 8 the batched paragraph and guides; section 9 the new names; decisions 8, 9, 12,
17, 18, 19, 23, 25, 26, 27, 28, 29, 32 and 33 amended; decisions 34 to 45 added. Design 08's lines that made
viscosity read solids' types are turned round the same day. After plan review 1 (same day): no equation check of the
stretch points (decision 35 revised); `ViscosityInputs::blocking_material_faces`; the build number read through
pressure's first piece; `FreeSolidForViscousSolve` with `solid_entry` last and every record's offsets; the
declarations of the passes, the inner solve and the push; the fit's candidates as the grid's, `kMaxFitPositions` and
`ComputeFittedChangeFrom`; the stack entry as pressure's; the scenes of the tilted and driven plates; section 7's CPU
sizes and the order after the inclined lift (Rulings 23, 24); the words the review listed replaced.
After plan review 4 (same day): rule (a) asks the solid from the missing face and measures `d` along the pair axis
with a floor, the fitted point's solid point is a surface point of the nearest solid of finite slip length (decision
46, after reading `main`); a face given on a closed side is given in both arrays (decision 47); `alpha` written
`own_motion_kept` in the advice header and its tests.
After plan review 5 and the wall-rules investigation (owner W1 to W6, same day): decision 46 rewritten (option D):
the edge rule at solid planes on the cell face planes only, a cell crossed by a solid giving fitted points; rule M with
(m1) to (m4); rule (a) by the solid's face on the face plane, `d = h / 2`; `kMinStickDistanceShare` replaced by
`kSolidPlaneTolerance`; the slip coefficient `0.5 / sqrt(d (d + lambda))`; the material stick at `h / 2`; a solid-flow face
read at its solid flow; the fitted solid point sorted by its surface point (`NearbyFacePosition::sort_key`) and the
fit's candidates limited to read faces; `kMovingSolidNotSupported` and `has_driven_solid_through_cells` become
`kSolidThroughCellsNotSupported` and `has_solid_through_cells` for fixed and driven solids, lifted with three plates;
`kThinSolidNotSupported` and `has_thin_solid_in_viscous_liquid` added (20 errors); section 7's flags, Navier, edge
rules and material cases.


**Open** (for the owner; the two A18 open points, sealed gas and springy solids beside a viscous liquid, are
decided by A24 and option C):

- (Removed by A57: `kSmallestVisibleViscousEffectPerStep`.)
- (Answered by A74, 2026-11-15: contact has a cylinder; the test is `RotatingCylinder_TorquePerLength` with a square outer box, decision 33.)
- A rate point reading two different solids reports the force of the lower solid index only (decision 26); the
  per-solid force then misses the other's share of that rate point (rare: an edge between two solids).
- Reconcile-todo item 23 (independent review of the A24, A26, A27 derivations): a definition task of the plan
  (decision 38); the m x m block of decision 25 waits for the solids group.
- (Answered by A26 and A27: the slide at a material face and the free-solid exclusion.)
- The near material faces and "the rest of the material keeps its velocity this step"; the set with the larger face mass
  at a shared face; free solids left out of the outer diagonal; a second free solid in one rate point folded at its
  velocity before pressure (decisions 18, 19).
- The inner limit of 256 at the syrup scene's finest cells (section 6): the bound says 281 at 1.25 mm and 5 ms; the
  GPU run measures it.
- The outer direction (decision 36): chosen on the counts the scene tests print.
- Solid planes off the cell face planes (decision 46): first order through fitted points, and closed to users until plan
  Task 38's lift passes. The exact rule there (the crossing form of plan review 5 with its four extra rules, or a
  wall term per cell from `liquid_covered_area`) is later work with its own definition task, after the solids module.
- Pressure's geometry tests exact zero for a solid plane (`pressure/geometry_clip_math.h:330-345`, `liquid_surface.h:276-282`), not
  `kSolidPlaneTolerance`. A plane at a non-binary coordinate (0.04 m, w 0.01 m) is closed or open whole by the sign of
  round-off, and the cells beside it get slivers of open volume. Every viscosity test scene with a solid plane (those
  built on pressure's builders too) snaps a distance within the tolerance of 0, on the smallest cell width of the scene,
  to exactly 0 and checks that its box faces are closed and its box cells `kSolid` (plan Task 13); production needs the same snap where the solid distance is filled (pressure or the solids module),
  or the flag admits planes that pressure's geometry reads as open.
- The fitted force at a solid of finite slip length is first order, not the exact force of rule (a) (decision 46).
- A material surface off the cell face planes: the material stick takes `h / 2` (decision 46).
- A plate or box thinner than a cell with viscous liquid on both sides: `kThinSolidNotSupported`; two rate points
  per split edge later. A solid one to two cells thick off the cell planes, with liquid on both sides, passes that
  check, and a fitted point beside it may read a face beyond it.

## 12. As built (2026-12-24)

Code commit "Pin the passes stack at the measured 512 bytes" (7a97a8bc, branch `rebuild`, pushed, 185 commits from
c4f976ff), folder `src/fluidity/viscosity/`, tests in `tests/viscosity/`. The ledger is
`.superpowers/sdd/2026-12-21-rebuild-06-viscosity/progress.md` of the code checkout (local, not in git); "ledger
Ruling N" below is its numbering, not section 11's. Ledger Rulings 1 to 22 (the pre-flight, the Fable cross-check and
the plan rewrite) are already applied in sections 3 to 11; so are the wall rules of option D (owner W1 to W6).

**Public headers.** Shared (S, device-compatible): `viscosity_error.h` (`ViscosityError`, `ViscosityFailure`, 32
bytes), `viscosity_status_record.h` (40 bytes), `deformation_rate.h` (`DeformationRatePoint`, `RatePointKind`,
`RatePointUse`, the two weight formulas, the volume mixture), `fitted_change.h` (`kFitReach`, `kFitIndependence`,
`kMaxFitPositions`, `NearbyFacePosition` 40 bytes, `ComputeFittedChange`), `viscous_solid_types.h`
(`ViscousMaterialFace` 48 bytes, `FreeSolidForViscousSolve` 112, `ViscousPushOnSolid` 48). Private shared steps
headers: `rate_point_steps.h`, `rate_point_build_steps.h`, `viscosity_pass_steps.h`, `velocity_solve_steps.h`,
`velocity_solve_device_steps.h` (`InnerSolveControl`, 160 bytes), `solve_viscosity_and_pressure_steps.h`,
`viscous_push_steps.h`. CPU only: `viscosity_buffers.h`, `viscosity_memory_estimate.h`, `viscosity_capability.h`
(`ViscositySceneSummary`, `CheckViscosityCanRun`), `viscosity_advice.h`, `rate_points.h` (`RatePointInputs`,
`BuildRatePoints`), `viscosity_passes.h` (`ComputeScaledPointRates`, `ComputeMomentumFromVelocity` and its `OnValues`
form, `ComputePowerLostToViscosity`), `velocity_solve.h` (`ComputeVelocityDiagonal`, `SolveVelocity`),
`solve_viscosity_and_pressure.h` (`SolveViscosityAndPressure` and the two test forms `...ReportingWrites`,
`...ReportingSolves`), `viscous_push.h` (`ComputeViscousPushOnSolids` and its `OnValues` form),
`viscosity_error_message.h`, `failure_mapping.h` (grid, buffer and processor failures) and `pressure_failure_mapping.h`
(`ToViscosityFailure`, total over `PressureFailure`). Private loop headers: `velocity_solve_loop.h`,
`solve_viscosity_and_pressure_loop.h`, `viscosity_pass_call.h`. GPU halves (`<name>_gpu.h` with `<name>_gpu.cu`):
`rate_points`, `viscosity_passes`, `velocity_solve`, `solve_viscosity_and_pressure`, `viscous_push`, and
`viscosity_stack_gpu.h` (`kViscosityStackBytes`, the largest of the five stack constants). Test support, in
`testing/`: `viscosity_scenes.h` (every scene of section 7), `steps_of_scene.h`, `rate_point_fixture.h`,
`gpu_rate_point_mirror.h`, `gpu_scene_run.h`, and the references the tests compare with:
`nearby_face_positions_reference.h`, `rate_point_sets_reference.h`, `edge_rules_reference.h` (the hand cases of
`tests/viscosity/data/edge_rule_cases.txt`), `coupled_terms_reference.h` (the dense step of the 2 x 2 x 2 coupled
scene) and `viscosity_main_comparison_cases.h`.
The exact-fraction reference of the fit is the Python program `reference/viscosity/fitted_change.py`, with its cases in
`tests/viscosity/data/fitted_change_cases.txt`. The rule `viscosity-pressure-include` (`tools/check_rules.py`) holds
the operator part to pressure's geometry headers; only the joint solve and the failure map include pressure's
equations, buffers and solve headers.

**What was built against the design.**
- The operator `K = M + dt E^T W E` over the face velocities, as sections 5.1 to 5.6 give it: stretch points (one per
  cell and axis with liquid, divisor the open volume, weight from the filled volume), edge shear points (rule (a) at
  solids on the cell face planes with the slip coefficient `0.5 / sqrt(d (d + lambda))`, rule (b) elsewhere) and
  fitted points in cells crossed by a solid or beside a size change (four positions from `NearbyFaceList`, the exact
  choice of `fitted_change.h`, pinned by the Python reference). Coefficients are stored scaled by `sqrt(dt x W)`
  (`rate_point_steps.h`); the two passes and every dot product are one partial for each cell block, then
  `math::TreeSum` (`viscosity_passes_cpu.cc`, `velocity_solve_cpu.cc`).
- The joint solve (`solve_viscosity_and_pressure_loop.h`, one loop for both processors): an outer pressure loop with
  the diagonal direction (decision 36) around inner conjugate-gradient velocity solves with diagonal scaling (the
  candidate, then one solve for each direction), acceptance by `pressure::CheckFlowImbalance`, outputs written only
  after acceptance, the mark set last. Sealed gas blobs are unknowns `q_j` of the outer loop; near material faces are
  unknowns `w`; the cancel flag is read before each inner solve (ledger Ruling 119).
- Free solids: six unknowns each (`V`, `Omega` about the start origin, the centre of mass), the 6 x 6 block
  `m I3`, `I_start` plus the solid's rate point terms, checked symmetric positive definite and factored once a call
  (`velocity_solve_steps.h`). Their closed pieces, and since ledger Ruling 140 their partly blocked pieces, are
  columns `R` of `E` (below). Tests: `tests/viscosity/solid_scenes.test.cc`, `coupled_scenes.test.cc`,
  `operator_with_solids.test.cc`.
- The force report and the push on solids: `ComputeViscousPushOnSolidsOnValues` (`viscous_push.h`) gives
  `-dt R^T E_s^T W (E x + g)` for each solid of `RatePointInputs::solids`, one partial for each cell block and solid,
  then `math::TreeSum`, from the stored `R` of every rate point that stores that solid. Checked by
  `SolveViscosityAndPressure, FreeBox_PressurePlusViscousPushIsMomentumChange`, `ViscousPushOnSolids_OnePerSolidInOrder`
  (the plate's and base's pushes against an independent stick-stress sum to 1.7e-15 and 1.9e-16 relative) and the
  force tests of `liquid_force.test.cc`, `driven_solid.test.cc`, `inclined_solid.test.cc`.
- CPU and GPU forms of every pass, the rate point build (count, integer prefix sum, write, then the grouping by face),
  the inner solve, the joint loop (every coupling term: near faces, free solids, sealed blobs) and the push. The GPU
  forms run the same shared steps; each `*_steps_in_every_thread_order.test.cc` runs a GPU launch's steps on the CPU in
  launch order and in reverse and compares with the CPU call. The batched layout is not built
  (`kSolveInBatchesNotSupported`, below).

**Differences from sections 3 to 11.** Each can be checked in the code or test named.
- Outer cadence (ledger Ruling 121): section 6's "per outer iteration the CPU receives one small record" binds
  viscosity's own transfers (the 160-byte `InnerSolveControl`). The pressure pieces the loop calls on the GPU allocate
  and read their own one-entry states, as pressure's forms do under decision 43. Also, the GPU call makes four small
  reads in step 9, once a call, and the coupling outputs are copied to the caller's CPU spans after the pressure and
  velocity, so a failed GPU copy can leave the pressure, the velocity and some coupling outputs written, with the mark 0
  (`solve_viscosity_and_pressure.h`, last paragraph of Fails). Ledger Ruling 83: the GPU rate point build copies the
  snapshot's solids, slip lengths and ingredient viscosities on each call (three pieces of 256 bytes at most); section
  6's "the only transfers are" is untrue as written.
- Sealed share in the joint loop (ledger Ruling 130): in each equation cell of a `kSealed` blob the volume error that
  the correction works on is the error less that cell's share, by filled volume, of the blob's incompatible volume rate
  (`pressure::ComputeErrorLessSealedShare`, stage `kErrorLessSealedShare`), exactly as `SolvePressure` keeps its error;
  the check still reads the true error. Steps 10 and 11 of section 5 do not say it. Test
  `SolveViscosityAndPressure, SealedBlobWithALeftoverRate_IsAcceptedAsBySolvePressure` and its every-thread-order twin;
  without it the inclined scene's first step did not converge (a sliver cell of 3.6e-5 of its volume).
- Stretch points store the `R` of fixed and driven solids (ledger Ruling 129, the A60 amendment): A60 stored `R` only
  beside the stick term, so a tilted plate reported only its shear points' share of the stress, cos^2 (2 theta), a
  quarter at 30 degrees. Now a stretch point whose piece has a blocked part adds `sign x blocked_area / open_volume`
  times the blocking solid's velocity along the axis at the piece centre (with the arm) to its fixed-solid terms, for
  the report only; `rate_from_solids` is unchanged (`ApplyFixedSolidStretchTerm`). The blocking solid is
  `FindBlockingSolidOfPiece` (`rate_point_steps.h`): the nearest solid of finite slip length whose distance from the
  piece centre at its start pose is at most `kBlockingSolidReach` = 1.5 cell widths; a domain box is never a
  candidate, and a piece whose centre lies on a closed side of the domain box gets none; the lower index on a tie
  (strict `<` in the scan). When the nearest is a free solid it is kept, and the piece goes to the free-solid path
  below. Review note m-2 (Task 37): a point that reads a free solid stores it over a lower-index fixed solid, and
  "outer planes" means the closed sides of the domain box. Tests
  `BuildRatePoints, StretchPointBesideAFixedOrDrivenSolid_StoresItsCoefficients`,
  `FindBlockingSolidOfPiece, EqualDistances_TakeTheLowerIndexOfFiniteSlip` (two equal boxes, a nearer box, a free-slip
  box left out, the domain box never taken, out of reach -1).
- Free solids in `E`, not lagged (ledger Rulings 115 and 140, overturning Ruling 90). Section 5 step 2 read a free
  solid's blocked part at its motion before pressure, a source in `g`. As `mu` grew the drag stopped growing (a cube's
  speed saturated: 0.1879 m/s at `mu` 1, 0.02403 at 1000). Ruling 115: a piece closed by a free solid adds
  `sign x area / open_volume x R(piece centre)` to the point's free-solid coefficients; Ruling 140 does the same for a
  piece the free solid blocks in part, `sign x blocked_area / open_volume` on `R xi`, with no known rate from the
  motion before pressure (`ApplyOpenStretchPiece`; test `FreeBoxPartlyBlockedPiece_StretchPointStoresTheBoxMotion`).
  Measured: the cube's mu ratio 0.5000007; the settling sphere 3.863e-3 m/s where the lagged form gave 1.409e-2. The
  near material faces' blocked part also enters `E` through each blocking set's `w` (ledger Rulings 115, 117; the
  record grew from 32 to 48 bytes with `blocked_area` and `coverage_volume_rate`). Ledger Ruling 116: the expected
  value of `CubeSettlingInSyrup_StokesLinearity` comes from the discrete buoyancy `(n + 1) / n` of pressure's push.
- Fitted solid point at the given flow (ledger Ruling 144): the solid point's component along the solid's normal takes
  the given normal velocity of the face piece the surface point lies on (`FindGivenNormalVelocity`: the piece's
  `solid_volume_rate` over its blocked area), carrying decision 47's "both arrays" into the fit. Before, a big cell
  beside a sticking x end read the end at rest while the end face was given at the profile. Tests
  `FindFittedSolidPoint, AtAGivenFaceOnEachAxis_TakesTheGivenNormalVelocityAlongThatAxis`,
  `AnalyticScenes, LinearShearSizeChange_EndWallsTakeNoPushAlongXAtRatio1`. It moved the size-change channel's error
  from 6.13e-3 to 1.35e-3 m/s.
- Kept pairs (design step 11, as written): when `kept_response_count` pairs are held, all are dropped; the code sets
  the count back to 0 so the next pair is written at index 0 with nothing before it to make it orthogonal to
  (`ApplyPressureCorrection`). The outer direction takes the response's combination and both are divided by the
  response's norm, as `main` does (ledger Ruling 58).
- Edge rule (b), departures from `main` (ledger Rulings 68 to 71, 75): "shares an open connection" is the rebuild's
  own: a face piece of open area above 0 joining two cells of filled volume above 0, the wet set of the weight (`main`
  tests a link between two pressure cells and leaves 10 % of edges unconnected). A derivative with no usable pair
  makes the whole edge no rate point (Ruling 75, amending Ruling 70's "drop the derivative", which gave a rigid
  rotation a nonzero rate at a size-change surface edge); `kNoFacePairForShear` stays in `ViscosityError` and is never
  returned. Ties take the lower `FacePlaceIndex` of the pair's lower face, which differs from `main`'s scan order on
  about 11 % of ties (Ruling 71). A blocking material face also joins wet quarters (ledger Ruling 93; test
  `ComputeIsOpenConnection, ClosedFace_IsAConnectionOnlyWithABlockingMaterialEntry`). The edge owner is the lowest
  touching same-size `CellId` (Ruling 65).
- Rate point sets: every cell with `filled_volume > 0` has a viscosity, `kAir` surface cells included (Ruling 66);
  a fitted point of weight 0 is no rate point (Ruling 67); a border cell's viscosity is computed from the cell amounts
  where an edge point reads it, never written (Ruling 74); `kTooFewNearbyFaces` stays a build failure (Rulings 76, 79).
- Fitted points at a material (ledger Rulings 92, 101 to 104): a partly blocking near face crosses its cells, which
  take fitted points (`PartlyBlockingNearFace_CrossesItsCellsAndMakesNoEdgePointThere`). A fitted cell is at a
  material when any of its own faces is a near material face; each axis fit then takes the own near face of that axis
  with the lowest face place as its material position (its centre and its `w`), no distance and no tolerance
  (`FindNearFaceOfCellAxis`). The section's "the nearest near face of that axis" is replaced by this local rule.
- The storing rule at a point reading two solids (ledger Ruling 110): the lowest-index solid with a nonzero
  coefficient is stored (a side of slip length +infinity has coefficient 0 and is passed over), not simply the lower
  index. A third free solid in one point is `kInternalFault` (no geometry gives it); a third fixed or driven solid of a
  stretch point is not reported.
- `D`'s name and sign (ledger Ruling 91): the code and paper keep pressure's flow imbalance, inflow minus outflow,
  with the push `-dt D^T z`; section 5's "flow-imbalance operator `D`" in the `Velocity unknowns` and `Solvable`
  equations reads as the divergence there. The 6 x 6 block assumes the origin at the centre of mass, `I_start` in
  world axes about it.
- Records and checks: `ViscousMaterialFace` is 48 bytes (above); the near faces' velocity before pressure and the free
  solids' motion before pressure are stored in the buffers at `BuildRatePoints` (ledger Ruling 100); the one-source
  check also compares `face_piece_index` (Ruling 109); a duplicate `solid_entry` is `kBadInput` (Ruling 99); solid,
  ingredient and coefficient counts above the buffers' are `kBuffersTooSmall` on both processors (Ruling 83); blob
  count above `max_sealed_gas_blobs` is `kBuffersTooSmall` (Ruling 96). The working vectors are 6 for each
  near face and 5 of six values for each free solid (`kMaterialFaceVectors`, `kFreeSolidVectors`; Ruling 122).
- Memory (section 6): the syrup figure is 1,317,114,112 bytes on the GPU and 1,287,005,952 on the CPU, the design's
  table 1,238,996,324 (`ComputeViscosityBufferBytes, HalfAMillionCells_IsTheSyrupSceneFigure`): 3.75 face places a cell
  by the block rule, nine face vectors, plus the order and sum buffers the sentence leaves out (1.09 GB in section 6).
  The blob vectors are 70 pieces of 256 bytes (`max_sealed_gas_blobs` values each), not "70 x 8 B per blob" (Ruling 97).
- Advice (ledger Ruling 60): `r` is an upper bound over the run (the cautious side), not a lower bound, at section 3's
  advice comment, section 5's advice paragraph and section 8.
- Scenes (section 7): channels two cells across (Ruling 34); channel ends given in both arrays (Ruling 43);
  `ShearChannelSettings::ends_stick` for the exact linear-shear and shear-wave checks, since free-slip x ends leave
  the first z-face column off (Rulings 85, 86); free-solid scenes hold the pose between steps (Ruling 33); scene solid
  distances snapped to 0 within `kSolidPlaneTolerance x w` (Ruling 52); the layer-with-box scenes at 8 x 8 x 16 cells
  of 0.025 m (Ruling 107); the scene stepper carries each near face's solved velocity (Ruling 111); tighter stop rules
  where a miss was solve error (Rulings 112, 126). Ledger Ruling 135: the driven plate scene gives the plate's speed
  at the X faces it covers (its fault gave the wrong sign). Ledger Ruling 141 E: the cylinder's given velocity is read
  at the centroid of the blocked part of a cut face. The design rows met only on a changed scene or value (sheared
  plate 15/16, floating box 625 kg/m3, cube density ratio 3, the Couette free-slip records, the neutral cube on a
  0.24 m channel, the springy layer at 16 cells; ledger Rulings 112, 113, 116, 118) are listed with their numbers in
  `docs/known-open-physics.md`, "Design tests of the viscosity module met only on a changed scene or value".
- Test forms: two private test forms of the joint solve (`...ReportingWrites`, `...ReportingSolves` with
  `OnInnerSolveStarting` and `OnInnerSolveFinished`; ledger Ruling 120); unit tests over 50 ms moved to functional
  tests (Ruling 64).
- The other plan decisions of sections 3 to 11 are delivered as written.

**Capability flags** (`viscosity_capability.cc`, `viscosity_error.h`).
- `kInclinedSolidNotSupported` lifted (no call returns it; the value is kept). `InclinedSolid,
  ShearBetweenTiltedPlates_MiddleBoxPushIsMuUOverSpacing` (`tests/viscosity/inclined_solid.test.cc`): the middle box
  of the upper plate tilted by 30 degrees reads 2.15598 Pa against 2 Pa, +7.8 %, within 10 %, 15.2 s release; flat
  plates 2.06. It needed ledger Rulings 129 and 130.
- `kSolidThroughCellsNotSupported` kept. Of the three driven plates (n 32, 10 steps) only `z_w` 0.53 meets 5 %
  (`DrivenSolid, PlateAt053_PushIsMuUOverHeight`, 1.809 Pa, 4.1 % low); 0.51 reads +46.4 % and 0.515625 -63.1 %.
  Measured causes (ledger Ruling 135): pressure's clip reads a crossed cell beside a closed side with half its liquid
  (0.16 open where 0.32 is liquid at 0.51), the fitted point's weight covers the cell's whole liquid volume while its
  rate spans half the layer, and 10 steps are far from steady. The base box is 3.4 % low and meets 5 %
  (`ThreePlates_BaseBoxPushIsMuUOverHeight`). The rotating cylinder stays behind it too (ledger Ruling 138).
- `kSizeChangeNotSupported` kept. Ten of twelve linear-shear cases meet 10 %; the ratio 1000 at n 16 misses at both
  step durations (plate +62.7 % and +50.9 %). Cause A (ledger Ruling 145, a design limit): the viscosity jump lies on
  the size change, so every shear point there is a fitted point of one cell's viscosity, and a big cell's fit reads
  the secant across the kink (334 times the Couette rate above the change). Its reach grows with channel length: at
  n 32 the case passes at 4 and 8 small cells along x and misses from 16 (0.108 to 0.475 at 64; ledger Ruling 147). With
  the jump moved to z 0.75 all cases pass. The planar extension meets all twelve.
- `kSolveInBatchesNotSupported` kept: `BuildViscosityBuffers` fails with it when `max_loaded_blocks` is above 0
  (owner Q4, O7). A missing feature: pressure's batched GPU passes do not exist.
- `kThinSolidNotSupported` kept: on the cell planes the build fails `kLiquidAtEdgeNotConnected`; off them a fitted
  point reads shear across the solid. Two rate points per split edge is later work.

**Measured counts and seconds** (release, CPU, as the tests print them; outer iterations, inner solves, inner
iterations).
- `JointSolve, OuterCountProbe`: syrup column 19, 39, 956 in 0.029 s; closed box n 20: 19, 39, 1,538 in 0.41 s;
  3.3e-8 to 3.9e-8 s per operator use and cell.
- Nearly inviscid against `SolvePressure`: 28 to 29 outer. The coupled dense comparison: at most 8 outer (pinned); a
  three-pair case 63. The coupled scenes of Tasks 29 and 31: at most 57 and 54 outer, each under 20 s
  (the decay test of `coupled_scenes.test.cc` 19.0 s).
- Free solids: `CubeSettlingInSyrup_StokesLinearity` 1.3 s a run; `NeutralCubeInShear_TurnsAtHalfTheShearRate` 20.0 s;
  the settling sphere 399, 818, 50,940 in 10.7 s (69.7 s debug).
- Inclined plates 15.2 s (103 s debug, so its 60 s bound is release only). Driven plates at 10 steps: 140, 290, 1,860
  (0.53, 0.017 s); 109, 228, 2,726 (0.51); 107, 224, 1,568 (0.515625).
- Size change: the ratio 1000 n 16 cases 24 outer each, 1,899 and 1,566 inner iterations; the long n 32 channel 220 and
  193 outer, 8.4 and 5.4 s; the size-change channel known open 72, 154, 996.
- The cylinder at w 0.025, 0.0125 and 0.01: 178 / 366 / 4,912 (0.058 s), 350 / 710 / 51,096 (1.8 s), 560 / 1,130 /
  120,955 (9.1 s); at w 0.005 the first step fails `kVelocitySolveDidNotConverge` in 0.221 s.
- Stack (`ptxas` for sm_86, sm_89 and sm_120, bytes per thread, CUDA check 28 at 3a6ead3d; no device source changed
  after it): `kRatePointStackBytes` 10,256 (`CountPointsOfRange` on sm_86 and sm_89, with 196 bytes of spill stores;
  8,912 on sm_120), `kViscosityPassStackBytes` 512 (`ApplyRecordMomentumOfRecords`), `kVelocitySolveStackBytes` 800,
  `kJointSolveStackBytes` 512, `kViscousPushStackBytes` 512, all without spills but the rate points.
  `kViscosityStackBytes` is their largest, 10,256. The rate point figure had been 7,776 at CUDA check 8; it reached
  10,192 to 10,512 from CUDA check 24 (74817faf), when the 56-byte solid record `PointSolid` and the material points
  went into every per-cell point struct, while the pin stayed at 7,776 until 67a4777e (ledger, CUDA checks 28 to 32).
  Before that repin the stack the program sets, the largest constant, was 7,776, below the 10,256 the rate point build
  needs, so that build could not have run on a GPU. The passes pin read 0 against a measured 512 until the next pin
  fix; that drift had no effect, since 512 is below the largest constant. At 10,256 bytes the rate
  point build is the largest stack in the program, 2.4 times the next module's: the driver reserves it for every
  resident thread, about 2.0 GB on an RTX 4090 (owner item below).
- Measured on the CPU only: the launch count (about 5,898 launches an inner solve at 256 iterations), the seconds per
  outer iteration, the buffer bytes per cell against 2,180 and the inner count at the syrup's 1.25 mm cells (bound 281
  above the limit 256, so `syrup_sizing_on_gpu`'s 1.25 mm test fails by design) are the owner's run's.

**Known open** (`docs/known-open-physics.md`; each `DISABLED_..._KnownOpen` test runs as a `WILL_FAIL` ctest entry).
- `AnalyticScenes, ..._SticksToSolids_SizeChangeChannelKeepsTheLinearProfile_KnownOpen`: 1.35e-3 m/s against 1e-10;
  the checkerboard where edge points meet fitted points (ledger Ruling 88).
- `AnalyticScenes, ..._LinearShearSizeChange_ForceAtRatio1000N16_KnownOpen` and the two long-channel entries (n 16,
  n 32): cause A above.
- `AnalyticScenes, ..._StretchedLayerSizeChange_SurfaceJustOverTheChange_...` (fails `kTooFewNearbyFaces`, pinned by
  `..._SurfaceInTheBigCellsOverTheChange_FailsTooFewNearbyFaces`) and `..._SurfaceInABigCell_...` (-0.12 and -0.16 Pa).
- `AnalyticScenes, ..._StretchedLayer_SurfaceCellPressureIsMinusTwoViscosityRate_KnownOpen`: -0.104 Pa against -0.2;
  a `kAir` cell with liquid keeps its stretch points and has no equation, so `p_T = outside - 2 mu a (f_T - f_above)`
  (ledger Ruling 127); `StretchedLayer_PressureAndStretchAreTheDerivedDiscreteValues` pins the derived values.
- `DrivenSolid, ..._PlateAt051_...` and `..._PlateAt0515625_...`: +46.4 % and -63.1 % (ledger Ruling 135).
- `LiquidForce, ..._RotatingCylinder_TorquePerLength_KnownOpen`: does not converge at w 0.005 (the fit's
  independence 1e-4 accepts nearly coplanar positions; ledger Ruling 141 B); 10.4 to 19.4 % on coarser cells.
- `LiquidForce, ..._SettlingSphere_BalancesNetWeight_KnownOpen`: drag 9.135e-3 N against 4.109e-3 N, the discrete
  buoyancy 12.2 % low at w 0.005 (ledger Ruling 141 C); `SettlingSphere_DynamicPressureOpposesMotion_...` passes.
- `kSolveInBatchesNotSupported` and `kThinSolidNotSupported`: missing features, no test.
- The pinned unsupported layout of ledger Task 27 N4: a material surface on a size change from the fine side fails
  `kTooFewNearbyFaces` (`rate_points.h`, its test).

**GPU: compiled, not run.** No viscosity device code has run on a GPU. The full gate with the CUDA build and the GPU
clang-tidy passes at ce9910be (CUDA check 32, after checks 28 to 31 found four include and naming errors in the GPU
tests and the two stale stack pins above). The Opus device review of the GPU tests (ledger, Task 41) found that the
repeat-run and rate point GPU tests read their buffers with the whole-buffer `ReadBuffer` and a shorter span, so they
could not pass on any GPU and compared zeros; fix rounds 1 and 2 read by slice, hash every output of the repeat runs
(the solid terms, cell viscosity, point rate and push on solids), compare the push on solids in the scene tests at
`kPushToleranceFactor` 100 times the velocity's relative bound (derived on the n 16 shear channel only; owner item
below), and name the GPU run's faults. Commit subjects that touch GPU code end with "GPU: compiled, not run". The record
in `docs/gpu-runs.md` lists nine programs for the owner's run: `rate_points_on_gpu` (7 tests), `viscous_push_on_gpu`
(6), `velocity_solve_on_gpu` (5), `solve_viscosity_and_pressure_on_gpu` (10), `viscosity_passes_on_gpu` (8),
`viscosity_stack_on_gpu` (3), `viscosity_scenes_on_gpu` (7: three scenes step by step against the CPU, the
two-viscosity shear at n 16 and ratio 10, the settling cube and the settling sphere; and the design sizes the CPU
does not reach: the cube in a 0.12 x 0.12 x 0.2 m box at w 0.0025, 80 steps, the sphere in a 0.2 m box at w 0.004, 40
steps, a drag about 33 % high expected, and the cylinder at its design height 0.1 m), `repeat_runs_on_gpu` (2) and
`syrup_sizing_on_gpu` (2, a column at rest standing in for the pour, since no pour builder exists). Its "Not written"
list gives the section 7 tests with no GPU form yet: the analytic tests but the n 16 ratio 10 shear, the coupled-terms
tests, the sticking and free-solid tests, the force, slip and memory tests and the comparison with `main` (ledger
Ruling 150).

**Open owner questions.**
- Ledger Ruling 121: accept pressure's per-piece one-entry state allocations and reads inside the outer loop on the
  GPU, or have pressure's forms take a held state so the loop reads one record only.
- Ledger Ruling 124: the messages were rewritten locally before the push (14 commits: the stem "refus", two false
  "Lift" subjects, the missing GPU line, "The other eleven", and "row", "gap" and "kernel" in nine bodies), every tree
  unchanged and every note kept. Open: widening the message hook, which let all of them through.
- Ledger Ruling 127: the free surface's normal stress is off by `2 mu a f_above`. Weight the stretch points of an air
  cell by 0 (reverses decision 35), or give every cell with liquid a pressure weighted by its fill (design 05).
- Ledger Ruling 129: confirm the A60 amendment (stretch points store the `R` of fixed and driven solids found by
  `FindBlockingSolidOfPiece`), including the free solid kept over a lower-index fixed one (m-2).
- Ledger Ruling 131: the inclined stress is still rising at 10 steps (1.94, 2.156, 2.253 Pa at 5, 10, 20): measure at
  10 steps as the design asks, or from the discrete steady state; and slivers at 15 degrees: add a minimum fill or a
  merge to the design, or leave 15 degrees unsupported.
- Ledger Ruling 135: off-plane driven and fixed solids stay closed until one of: crossed cells away from closed sides
  in the scene, a clip that reads each solid's field (design 05), a fitted weight over the volume between the solid
  point and the face, or a measurement from the discrete steady profile.
- Ledger Ruling 136 (with Ruling 79): the count of `kTooFewNearbyFaces` on a pour or splash step was not measured.
  Choose a fallback for the fit (a wider window at a size change, a neighbour's face, the edge stick at `h / 2`) or keep
  the failure; the same choice settles Task 27 N4.
- Ledger Ruling 140: confirm the design change of section 5 step 2 (a free solid's partly blocked pieces on `R xi`),
  and its edge cases: a piece blocked by a free and a fixed solid goes wholly to the nearer; a free solid of slip
  length +infinity falls back to the old rule; a closed piece whose centre is outside the free solid keeps the old
  path.
- Ledger Ruling 141: keep the fit's independence threshold at `main`'s 1e-4 (the cylinder does not converge) or raise
  it (1e-2 converges at 11.0 %, 149 s); and say what the sphere test should measure, since its 2 % on the drag is 0.2 %
  on the discrete buoyancy.
- Ledger Ruling 144: confirm the reading that the fitted solid point takes the face piece's given normal velocity.
- Ledger Ruling 145: a fit per side of a viscosity jump, or a sizing rule that keeps one size across a change of cell
  viscosity; and whether the size-change target is read at n 16 or n 32 (n 32 alone is no way out, ledger Ruling 147).
- Ledger Ruling 147: the n 32 long-channel miss grows with the channel length between its sticking ends; the cause of
  that reach is not found.
- Ledger Rulings 69, 70 and 75: the open connection and the dropped no-pair edges are method beyond `main`; accept
  them or return to `main`'s narrower test.
- Ledger Ruling 86 (with 88): given open domain sides, and the fitted point at a size change beside them; and the
  operator not holding a linear shear steady where edge points meet fitted points (pinned at 2e-2 and 2.5e-3).
- Ledger Rulings 92 (a), 93, 102 and 103: a partly blocking material face crosses its cells; a blocking material face
  joins wet quarters; the material stick reads the face centre, not the blocked part's.
- Ledger Rulings 112 and 113: the design sizes of the dragged layer (4 cells along x miss 2 %) and of the neutral cube's
  channel (0.12 m gives 0.1174 rad/s), both from the free-slip or given x ends.
- Ledger Ruling 116: pressure's push gives a free solid a buoyancy of `(n + 1) / n` (50 % high at 2 cells across);
  fixing it in pressure changes three expected values here.
- Ledger Ruling 118: at a corner edge line where two stick solids meet, the lowest-index rule stores one and folds
  the other at its known velocity, so its force is lost (the sheared plate's 15/16).
- Ledger Ruling 150 and `docs/gpu-runs.md`: the GPU forms of the section 7 tests listed as not written; and the inner
  limit (256) and outer direction (decision 36) to be decided on the pour's numbers or on the column's with that
  caveat.
- The rate point stack (ledger, Task 41 device review): 10,256 bytes per thread, about 2.0 GB of stack reserve on an
  RTX 4090. A count-only path for the count pass and moving the solid record out of the per-point structs should bring
  it back under 7,776. And a gate step that parses the `ptxas` frames of each `*_gpu.cu` and compares them with its
  `k<Op>StackBytes`, since two pins drifted unnoticed from CUDA check 24 to 28.
- The GPU push bound (ledger, Task 41 fix round 2): `kPushToleranceFactor` 100 against about 88 derived on the n 16
  shear channel; the cube and the sphere may need a looser bound after step 1 on the first hardware run.
- The owner notes of the ledger: the wall rules are new method beyond `main` (owner W1, ledger Ruling 42); AGENTS.md
  names clang-format 19.1 while the repository pins 23.1.5 and the gate runs it; Task 0 m3, the 90-minute CUDA job
  timeout to watch on the first CI run.

**Doc pointers.** `docs/known-open-physics.md` (every known-open test above and the design rows met on a changed
scene), `docs/gpu-runs.md` (the viscosity part of the first hardware run and the "Not written" list), and the method
paper sections `<sec-viscosity-solve>` and `<sec-viscosity-coupled>` in `docs/method-paper/fluidity-method.typ`.
