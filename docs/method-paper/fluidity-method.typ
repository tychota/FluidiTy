// FluidiTy: the method. Build from the repository root:
//   typst compile docs/method-paper/fluidity-method.typ out/paper/fluidity-method.pdf
//
// Typefaces. The owner's licensed MB Type library sets this paper; the fonts are never committed.
//   Text:     Equity OT A, a book face in the Ehrhardt tradition: compact, sturdy and even on the page.
//             Grade A suits PDF.
//   Headings, captions, tables, figure labels and procedures: Hermes Maia OT 3, a sans with flared strokes in
//             the Optima line, set at 0.88 of the old sans sizes because it runs wider.
//   Code:     Triplicate OT A with its code alternates (ss02).
//   Math:     New Computer Modern Math, bundled with Typst.
// Fallbacks, used by anyone without the licensed fonts: Libertinus Serif (bundled with Typst, a book face of
// similar colour and width), Libertinus Sans (free to download, a humanist sans close to the flared Hermes Maia)
// and DejaVu Sans Mono (bundled with Typst). Typst then warns about each missing MB name and the paper still
// compiles.
//
// Page: A4, 11 pt text on a 106 mm measure, about 70 characters per line.

#import "overflow_check.typ"
#import "pseudocode.typ": procedure
#import "figures/axes.typ": axes-figure
#import "figures/buffer_crossings.typ": buffer-crossings-figure
#import "figures/buffer_layers.typ": buffer-layers-figure
#import "figures/one_operation_two_processors.typ": run-on-figure
#import "figures/run_memory.typ": run-memory-figure
#import "figures/tree_sum.typ": tree-sum-figure
#import "figures/stable_order.typ": stable-order-figure
#import "figures/contact_solid_shapes.typ": solid-shapes-figure
#import "figures/contact_tolerance.typ": contact-tolerance-figure
#import "figures/contact_sweep_hit_slide.typ": sweep-hit-slide-figure
#import "figures/contact_response.typ": contact-response-figure
#import "figures/contact_round_solids.typ": round-first-hit-figure, round-solids-figure
#import "figures/contact_move_off_near_surfaces.typ": move-off-near-surfaces-figure
#import "figures/grid_staggered.typ": staggered-grid-figure
#import "figures/grid_face_pieces.typ": face-pieces-figure
#import "figures/grid_nearby_faces.typ": nearby-faces-figure
#import "figures/grid_parallel_build.typ": parallel-build-figure
#import "figures/particle_fields.typ": particle-fields-figure
#import "figures/particle_grouping.typ": particle-grouping-figure
#import "figures/particle_try.typ": particle-try-figure
#import "figures/particle_add_remove_order.typ": particle-add-remove-order-figure
#import "figures/particle_split.typ": particle-split-figure
#import "figures/particle_merge.typ": particle-merge-figure
#import "figures/same_side_weights.typ": same-side-weights-figure
#import "figures/grid_snapshots.typ": grid-snapshots-figure
#import "figures/filled_face.typ": filled-face-figure
#import "figures/fixed_order.typ": fixed-order-figure
#import "figures/pressure_partly_filled_cell.typ": partly-filled-cell-figure
#import "figures/pressure_face_piece_flow.typ": face-piece-flow-figure
#import "figures/pressure_air_pockets.typ": air-pockets-figure
#import "figures/pressure_ladder.typ": pressure-ladder-figure
#import "figures/pressure_coupled_faces.typ": coupled-faces-figure
#import "figures/pressure_solve_batches.typ": solve-batches-figure
#import "figures/viscosity_rate_points.typ": viscosity-rate-points-figure
#import "figures/viscosity_size_change.typ": viscosity-size-change-figure
#import "figures/viscosity_two_passes.typ": viscosity-two-passes-figure

#let serif = ("Equity OT A", "Libertinus Serif")
#let sans = ("Hermes Maia OT 3", "Libertinus Sans")
#let mono = ("Triplicate OT A", "DejaVu Sans Mono")

#show: overflow_check.install
#set document(title: [FluidiTy: the method])
#set page(
  paper: "a4",
  margin: (x: 52mm, top: 26mm, bottom: 34mm),
  numbering: "1",
  number-align: center + bottom,
)
#set text(font: serif, size: 11pt, lang: "en", costs: (widow: 100%, orphan: 100%))
#set par(justify: true, leading: 0.62em, spacing: 0.62em, first-line-indent: (amount: 1.2em, all: false))
#set block(spacing: 1.2em)

#set heading(numbering: "1.1")
#show heading: set text(font: sans, weight: "bold", number-type: "lining", hyphenate: false)
#show heading: set par(justify: false)
#show heading.where(level: 1): set text(size: 1.2em)
#show heading.where(level: 1): set block(above: 2em, below: 0.9em)
#show heading.where(level: 2): set text(size: 1em)
#show heading.where(level: 2): set block(above: 1.5em, below: 0.7em)

#set raw(theme: none)
#show raw: set text(font: mono, features: ("ss02",), size: 1em / 0.8 * 0.85, ligatures: false)
#show raw.where(block: true): set par(justify: false)
#show raw.where(block: true): set block(inset: (left: 1.2em))
#show terms: set par(justify: false)

#show table: set text(font: sans, size: 7.92pt, number-type: "lining", number-width: "tabular")
#set table(stroke: none, inset: (x: 0.6em, y: 0.4em))

#show figure.caption: set text(font: sans, size: 7.92pt, number-type: "lining")
#show figure.caption: it => block(width: 100%, align(left)[
  *#it.supplement #context it.counter.display(it.numbering)#it.separator*#it.body
])
#show figure.where(kind: "procedure"): set figure.caption(position: top)
#show figure.where(kind: table): set figure.caption(position: top)
#set figure(gap: 0.9em)

// Only an equation with a label gets a number, so a `Read:` line in the code can name it and the reader can find
// it. An unlabelled display equation stays unnumbered and does not advance the count.
#set math.equation(numbering: "(1)")
#show math.equation: it => {
  if it.block and not it.has("label") and it.numbering != none {
    counter(math.equation).update(count => count - 1)
    math.equation(it.body, block: true, numbering: none)
  } else {
    it
  }
}

// Title block.
#block(below: 1.6em)[
  #set par(justify: false, first-line-indent: 0pt)
  #text(font: sans, size: 19.4pt, weight: "bold")[FluidiTy: the method]
  #v(0.3em)
  #text(font: sans, size: 10.6pt)[How the simulation works, written for programmers]
]

This paper describes the method that the FluidiTy code implements. FluidiTy simulates liquids, gas, snow and
springy solids for Blender. The paper is written for a good C++ programmer who has never read a fluid simulation
paper, and it grows section by section: each module of the code adds its section in the same commit as its code,
and each code file names the section it follows on its `Read:` line. A section shows its idea in a drawn figure
and its main procedure as numbered steps, and the steps match the `// Step N:` comments in the code. Today the paper
holds what every module shares: the conventions, the notation, how one operation runs on either processor, how a
sum of many doubles is added in one fixed order, and how items are put in an order that never depends on timing.
It also holds the first module, contact with solids: how a particle moves during a step when solids are in its
way, and the second, the grid: where the simulation keeps its values, and which faces a particle reads and writes. The
third
is the particles: what a particle carries, how particles are grouped by cell block, and how a try is committed. The
fourth is the transfer: how velocity moves between the particles and the grid, and back.

= Conventions <sec-conventions>

== Units

Every physical quantity is in SI units: metres, seconds, kilograms, and the units built from them, such as m/s for
a speed, Pa for a pressure and kg/m³ for a density. Angles are in radians. A name in the code says the kind of
quantity in words (`step_duration`, `open_area`), and the first thing its comment states is the unit.

== Axes and gravity

Positions use right-handed axes with Z up, as Blender does. Right-handed means: point the fingers of the right hand
along X and curl them toward Y; the thumb then points along Z. Gravity points along (0, 0, −1). The six sides of a
box carry Blender's viewport names: left (−X), right (+X), front (−Y), back (+Y), bottom (−Z) and top (+Z).

The proof of concept that came before this code, like many papers, describes scenes with Y up. A quarter turn
about X carries such a description to ours (@fig-axes). In matrix form, with matrix rows (1, 0, 0), (0, 0, −1) and
(0, 1, 0),

$ mat(x_"Z up"; y_"Z up"; z_"Z up") = mat(1, 0, 0; 0, 0, -1; 0, 1, 0) mat(x_"Y up"; y_"Y up"; z_"Y up"). $

The turn keeps X. It takes the old vertical, Y, to Z, and it takes the old Z, which pointed at the reader, to −Y.
Seen as a motion of the axes, it lifts the Z arrow from the reader until it points up, while the world and gravity
stay where they are.
Gravity (0, −1, 0) becomes (0, 0, −1). The matrix has determinant +1, so it keeps every length, every angle and the
order in which a triangle's corners go round. When an old result is compared with a new one, the old output is
turned with this matrix first.

Swapping Y and Z looks just as simple, but its determinant is −1. A swap is a mirror image, not a turn (papers call
it a reflection). It reverses the order of every triangle's corners, so a normal computed from a triangle's corners
to point out of a solid would point into it.

#figure(
  axes-figure(),
  placement: auto,
  caption: [A quarter turn about X carries the Y-up axes to the Z-up axes and leaves gravity pointing down the
    page. Unlike a swap of Y and Z, the turn keeps the order of a triangle's corners.],
) <fig-axes>

== Time labels

A step advances the simulation by Δt, the `step_duration`. Inside one step the grid velocity changes many times:
forces, waves, solids and the pressure solve all change it. Three moments are saved and named, and a saved copy of
a grid quantity ends its name with the moment it was saved:

/ `before_forces`: after the particles have written their mass and momentum to the grid, before gravity and
  the other forces act (the `SaveGridBeforeForces` stage).
/ `before_pressure`: after the forces and the solid collisions, just before the pressure solve.
/ `after_pressure`: after the pressure solve (the `SaveGridAfterPressure` stage). This is the velocity the
  particles read back.

Papers write these three moments as superscripts; @sec-notation lists them.

== Two velocities per particle <sec-particle-velocities>

A particle carries two velocities, held together in one value of the type `PerParticleVelocity<T>` from
`base/per_particle_velocity.h`. Its field `for_next_step` is kept on the particle for the next step, and its field
`for_this_step` moves the particle during this step. They differ, for example, when a particle meets a solid that
does not react: it slides along the surface for the rest of the step but keeps the velocity it had before the hit for
the next step.

== What "same GPU, same input, identical output" promises

The promise: the same build, run twice on the same GPU with the same input, writes the same bytes in every output
(papers call this determinism). The CPU path makes the same promise on one machine with one build. Three rules keep
it. Every sum is made of plain doubles added in a fixed order, never with floating-point atomics, whose order depends
on which thread arrives first. Reductions follow a fixed tree (@sec-fixed-order-sums). When several items fail,
the one reported is the first by stable id. Repeat-run tests hold the code to this promise: they demand identical
bytes.

What it does not promise: the CPU and the GPU do not give the same bits for a whole operation. They agree within a
tolerance that each module states, as an absolute floor plus a term relative to the size of the value. Nor are
results bit-identical across GPU models, compilers or machines. The reason is that floating-point addition depends
on order. In doubles, (0.1 + 0.2) + 0.3 gives 0.6000000000000001, while 0.1 + (0.2 + 0.3) gives 0.6. The CPU loop
and the GPU function add the same numbers in different orders, so their last bits can differ. The sums of
@sec-fixed-order-sums are the first exception: they add the same pairs in the same order on both processors, so they
give the same bits, unless the result is NaN, whose bits IEEE 754 leaves open. The count rule of
@sec-adjust-count is a second exception: one coding of its steps runs on both processors, in a fixed order, with no
contraction and only addition, subtraction, multiplication, division and square root, so its counts, places, ids,
snapshot bytes and energies are the same bits. The face sums of @sec-fixed-order are a third, and they are an
exception to the padded tree: one writer for each face visits its particles in a fixed order, a face has few
contributors, and both processors call the same formulas in the same order with contraction off, so the expected
difference is zero (the GPU tests still compare within loose bounds).

A single math function has no sum whose order could differ, so it is a narrower case than a whole operation, and
the math functions that the shared formulas call come in two groups. Floor, absolute value, minimum, maximum and
square root give the same bits on both processors, and so does a formula built from them with addition,
subtraction, multiplication and division, such as the length of a vector. IEEE 754 fixes their results exactly:
the square root is correctly rounded, and both processors follow that rule for doubles. A NaN result, such as the
square root of −1, is the exception, since IEEE 754 leaves the bits of a NaN open. Cube root, exponential,
logarithm, power, sine and cosine call each processor's own library, which IEEE 754 does not require to round
correctly, so their last bits can differ, and so can a rotation built from them. A test that compares the
processors demands equal bits for a formula of the first group and a tolerance for any formula that uses the
second.

= Notation <sec-notation>

The code uses words, never paper symbols. @tab-notation pairs each symbol that stands for a code value with its
code word; a module that brings such a symbol adds it here. A symbol used only inside one derivation, such as the
coefficients of a quadratic, has no code word and is defined where it is used.

#figure(
  align(left, table(
    columns: (auto, auto),
    align: (center, left),
    table.hline(stroke: 0.6pt),
    table.header([*Paper symbol*], [*Code word*]),
    table.hline(stroke: 0.4pt),
    [$x$, $y$, $z$], [`x`, `y`, `z`: coordinates along X, Y, Z, in metres],
    [$Delta t$], [`step_duration`, in seconds],
    [$q^n$], [`..._before_forces`, where $q$ is any grid quantity],
    [$q^*$], [`..._before_pressure`],
    [$q^(n+1)$], [`..._after_pressure`],
    table.hline(stroke: 0.4pt),
    [$T$], [`step_duration` in @sec-contact (the same value as $Delta t$), in seconds],
    [$"tol"$], [`contact_tolerance`, in metres],
    [$d$], [`distance` to a solid, in metres: positive outside, negative inside],
    [$g$], [gap, $d - "tol"$, in metres],
    [$mu$], [`friction`, no unit],
    [$bold(n)$], [`normal_out_of_solid`, a unit vector],
    [$bold(u)$], [`solid_velocity`, the velocity of a solid's surface, in m/s],
    [$a$], [`approach_speed`, in m/s: negative means approaching],
    [$bold(p)$], [a point in a solid's own axes, in metres],
    [$bold(o)$, $A$], [a solid's `origin` (metres, world) and `axes` (a rotation whose columns are its own axes)],
    [$bold(v)_"lin"$, $bold(omega)$], [a solid's `linear_velocity` (m/s) and `angular_velocity` (rad/s)],
    [$L$, $w_"min"$], [`largest_coordinate` and `smallest_cell_width`, in metres],
    [$t_0$], [`start_elapsed`, the part of the step already used, in seconds],
    table.hline(stroke: 0.4pt),
    [$l$], [`size_level` of a cell, 0 for the biggest cells (@sec-grid)],
    [$h_0$, $h_l$], [`biggest_cell_width` and the width of a cell of size level $l$, in metres],
    [$h$], [`cell_width`: the width of the active cell that holds a position, in metres],
    [$Q$, $Q'$], [the `weight_curve` and its slope (`WeightCurveValue`), no unit],
    [$bold(x)_p$, $bold(x)_f$], [a particle's `position` and a face piece's centre, in metres, world],
    [$bold(d)$], [a face's offset from the particle in cell widths, $(bold(x)_f - bold(x)_p) \/ h$; not the contact
      $d$],
    [$n_p$, $n_f$], [on one axis, the position's quarter of its cell (0 to 3) and a face centre's place, both in quarter
      widths from the cell's low corner, integers],
    [$"area"_f$], [the area of a face piece, in m²],
    [$w_f$, $bold(g)_f$], [the raw weight of a face (no unit) and its change with the position (1/m)],
    [$W$, $bold(G)$], [`weight_sum` (no unit) and `raw_weight_change_sum` (1/m)],
    [$hat(w)_f$], [`weight` of a `FaceWeight`, no unit; its change with the position is `weight_change`, 1/m],
    [$bold(m)$, $S$], [`mean_offset` (m) and `weighted_spread` (m²)],
    [$bold(r)_f$], [`offset_from_mean` of a face, the centred offset, in metres],
    [$n$], [`active_count`: the number of active cells in the list a grid is built from, in @sec-parallel-build
      and @proc-count-grid],
    table.hline(stroke: 0.4pt),
    [$bold(C)_p$], [`fitted_velocity_change`, a 3 by 3 matrix, in 1/s; $bold(C)_(p,k)$ is its part for axis $k$],
    [$bold(L)_p$], [`exact_velocity_change`, a 3 by 3 matrix, in 1/s; $bold(L)_(p,k)$ is its part for axis $k$; not the
      contact $L$],
    [$bold(v)^n_"grid"$, $bold(v)^(n+1)_"grid"$], [`grid_velocity_at_particle` in the snapshot before forces and in
      the one after pressure, in m/s],
    [$alpha$], [`own_motion_kept`, no unit, 0 to 1],
    [$beta alpha$], [`own_motion_in_travel`, no unit, 0 to 1],
    table.hline(stroke: 0.6pt),
  )),
  caption: [Paper symbols and their code words.],
) <tab-notation>

The pressure module adds the symbols of @tab-notation-pressure.

#figure(
  align(left, table(
    columns: (auto, auto),
    align: (center, left),
    table.hline(stroke: 0.6pt),
    table.header([*Paper symbol*], [*Code word*]),
    [$p$, $p_"carried"$], [the pressure of a cell and its `carried_pressure`, in Pa (@sec-pressure)],
    [$V$], [`filled_volume` of a cell, in m³; not a particle's rest volume $V_p$],
    [$A$], [`open_area` of a face piece, in m²; not the solid's axes $A$],
    [$rho_f$], [`face_density`, in kg/m³],
    [$d_"surf"$, $d_"solid"$], [`distance_to_surface` and `distance_to_solid`, in metres: negative inside; not the
      contact $d$],
    [$d_"low"$, $d_"high"$], [the part of the `pressure_distance` that lies in the low and in the high cell, in metres],
    [$b_"low"$, $b_"high"$], [the signed distance to the boundary of two liquids at the low and at the high centre, in
      metres: negative on the side of the lower material],
    [$sigma$, $kappa$], [`surface_tension` in N/m and `surface_curvature` in 1/m, positive where the liquid bulges out],
    [$theta$], [`liquid_share`, no unit, 0.05 to 1],
    [$K$, $K_0$], [`bulk_stiffness` and its value at rest, in Pa],
    [$J$], [`volume_ratio`, no unit: current volume over rest volume],
    [$r_p$], [a particle's radius in the distance to the surface, in metres],
    table.hline(stroke: 0.6pt),
  )),
  caption: [Paper symbols of the pressure and their code words.],
) <tab-notation-pressure>

= One operation, two processors <sec-run-on>

Every operation can run on the CPU or on the GPU. In the operation `ParticlesToGrid`, for example, each particle
adds its mass and momentum to the grid faces near it. Callers see one public function for it, and two private files
implement it (@fig-run-on):

#block(inset: (left: 1.2em), grid(
  columns: (auto, 1fr),
  column-gutter: 1em,
  row-gutter: 0.62em,
  [`transfer/particles_to_grid.h`], [public: the function],
  [`transfer/particles_to_grid_cpu.cc`], [private: a CPU loop],
  [`transfer/particles_to_grid_gpu.cu`], [private: a GPU function],
))

The GPU function is run by many GPU threads at once. Callers never see which file runs.

One public function means a scene is written once, and a test runs the same case on both processors by changing
one value. The formulas both sides need, such as weight curves, contact response and material response, live in
shared headers. Each function there is marked `FLUIDITY_CPU_AND_GPU`, so that both the C++ compiler and the CUDA
compiler build it. A formula written twice drifts apart; written once, a fix reaches both processors. Loops,
memory layout and scheduling are not shared, because each processor wants its own.

#figure(
  run-on-figure(),
  placement: auto,
  caption: [The two implementations share their formulas, not their loops. Whole operations are compared within a
    tolerance; the shared formulas that use only correctly rounded operations are checked bit for bit
    (@sec-conventions).],
) <fig-run-on>

== The caller chooses where it runs

Where an operation runs is one value, declared in the shared header `base/run_on.h` so that any shared type can
carry it:

```cpp
enum class RunOn : std::uint8_t { kCpu, kGpu };
```

The caller chooses it when the simulation is built. Nothing ever changes it silently.
When the GPU was chosen and cannot run, the call fails; the code never moves the work to the CPU on its own. A
silent move would make a run far slower without saying why, and it would hide a broken GPU setup.

One function answers whether that choice can run here, before any work starts:

```cpp
std::expected<void, RunOnError> CheckCanRunOn(
    RunOn run_on);
```

It first settles two cases. Asked for the CPU, it succeeds. Asked for the GPU in a build that has no GPU code, it
fails with "GPU not built". Otherwise it runs the GPU math check of @proc-check-can-run-on: it does more than look
for a GPU, it evaluates the shared math on the GPU with fixed inputs and compares the results with the CPU's, bit
for bit. The check runs once per process, at the first call that asks for the GPU; every later call, from any thread,
returns the remembered answer. Many calls ask (every GPU buffer does, @sec-buffer), and the answer does not change
while the program runs. A GPU that fails the check therefore stays failed until the program restarts, and a GPU lost
after the check is reported by the next GPU call that fails.

The check can demand equal bits where whole operations cannot. It computes one value at a time, with no sum whose
order differs between the processors. It evaluates the shared vector and matrix helpers: a cross product, a dot
product, a fixed rotation matrix times a vector, a determinant, a length, a square root and a floor. These use only
operations that IEEE 754 defines as correctly rounded: addition, subtraction, multiplication, square root and floor.
On an NVIDIA GPU, double-precision arithmetic always keeps subnormal numbers, the numbers below the smallest normal
double, and always rounds division and square root correctly. Of the four device flags, only #box[`--fmad=false`]
changes double results: it forbids fused multiply-add, which rounds $a times b + c$ once instead of twice. The other
three, #box[`--ftz=false`], #box[`--prec-div=true`] and #box[`--prec-sqrt=true`], govern single precision; they are
set so that no float code escapes the rule. On the CPU, `-ffp-contract=off` and `/fp:precise` forbid fusing, and the
absence of fast-math keeps subnormal numbers. A fused multiply-add on either processor, flush-to-zero on the CPU (a
fast-math build, or a process that turns it on), or a broken driver therefore shows up as a differing bit.

#procedure(
  [`CheckCanRunOn(RunOn::kGpu)`, the GPU math check],
  <proc-check-can-run-on>,
  inputs: [None beyond the choice `RunOn::kGpu`, in a build that has GPU code.],
  outputs: [Success, or one of the three reasons below.],
  fails: [No GPU found; a GPU call failed; the shared math gave different numbers on the GPU.],
  ([Find a GPU], [Ask the CUDA runtime how many GPUs it sees. Fail with "no GPU found" if there is none or no
    driver answers. Fail with "a GPU call failed" if the runtime reports any other error.]),
  ([Build the fixed inputs], [Generate 32 inputs in the code from a small integer formula, so both processors start
    from the same doubles on every run. Several inputs are so small that their products are below the smallest
    normal double (papers call such numbers subnormal): flush-to-zero would replace them by zero. Several products
    are picked so that fused multiply-add would round their sum differently. None produces a NaN or an infinity,
    because the bit pattern of a NaN can differ between processors even when both are right.]),
  ([Compute on the GPU], [Copy the inputs to the GPU (a `Write`), evaluate the shared math there with one input
    per thread, and copy the results back (a `Read`). Fail with "a GPU call failed" if any call reports an
    error.]),
  ([Compute on the CPU], [Evaluate the same shared math on the same inputs, one after another.]),
  ([Compare bit for bit], [Compare the 64 bits of each GPU result with those of the CPU result, as integers.
    Compare bits, not values: the operator `==` treats +0 and −0 as equal. Fail with "different numbers" at the
    first result that differs.]),
  ([Report], [Succeed. The check changes nothing: it never switches the choice to the CPU. The answer, success or
    the reason for failure, is remembered for the rest of the process; later calls return it without running these
    steps again.]),
)

Module tests compare the two implementations of an operation as whole operations. They run the same cases on both
processors. Discrete outputs, such as ids, counts and which cells are active, must match exactly. Floating-point
outputs must agree within the module's tolerance. For one value computed as `cpu` on the CPU and `gpu` on the
GPU, the test demands

$ |"cpu" - "gpu"| <= "absolute floor" + "relative term" times |"cpu"|. $

A repeat-run test on one GPU demands identical bytes. Until #box[`docs/gpu-runs.md`] records a run on real hardware,
every GPU path is compiled, not run.

== Arrays on the chosen processor <sec-buffer>

Every module keeps its arrays (per cell, per face, per particle) in a buffer from `base/buffer.h`: an array of
fixed size built for one processor.

```cpp
std::expected<Buffer<double>, BufferError> buffer =
    BuildBuffer<double>(RunOn::kGpu, size);
```

Building a GPU buffer first asks `CheckCanRunOn`, whose answer is remembered after the first call (@sec-run-on), so
the math check does not run again for every buffer. A buffer never grows: a new size is a new buffer. Its memory
starts as zero bytes, is aligned to 64 bytes, and is freed when the buffer is destroyed, except for a buffer built
from the run's one block of memory, which frees nothing on its own (@sec-run-memory).

Values cross between the processors only through `WriteBuffer` (CPU memory to a buffer) and `ReadBuffer` (a buffer
to CPU memory) (@fig-buffer-crossings). Every copy to or from the GPU is therefore visible where it is called.
`CopyBuffer` copies between two buffers on the same processor. Two buffers on different processors are a bug in the
caller, not an error the call reports: same processor is a precondition, checked by an assertion in debug builds
only. Each copy also has a form that takes a slice: `count` items starting at index `first`. Sizes, slices and overlap
are checked
before any memory is touched, so a call stopped by one of these checks writes nothing. Two overlapping ranges, such
as two slices of one buffer or a span that points into the buffer it is copied to, are not copied, because a plain
byte copy between them would mix old and new values. A GPU call that fails during the copy is different: the values
of the target slice are then unspecified, a mix of old and new, while values outside the slice are unchanged.

A CPU buffer that is copied to the GPU every step can ask for memory locked for copies, which the GPU reads
directly. Without a usable GPU it gets ordinary memory, since nothing would gain from locking.

#figure(
  buffer-crossings-figure(),
  placement: auto,
  caption: [A buffer lives in the memory of one processor. Values enter or leave a buffer only through
    `WriteBuffer` and `ReadBuffer`, the only calls that cross between CPU and GPU memory. `CopyBuffer` copies
    between two buffers of the same processor; two buffers of different processors break its precondition.],
) <fig-buffer-crossings>

`Buffer` has two layers (@fig-buffer-layers). Its typed functions, templates in `base/buffer.h`, check sizes and
slices, the only checks that need the value type. They then call untyped byte functions (`base/buffer_bytes.h`),
which pick the processor and copy with `memcpy` on the CPU or with the CUDA runtime on the GPU.

#figure(
  buffer-layers-figure(),
  placement: auto,
  caption: [The two layers of `Buffer`. The byte functions exist once for every value type and are defined in one
    CPU source file, so the templates hold no conditional compilation and name no GPU call.],
) <fig-buffer-layers>

=== The memory estimate and the processor description <sec-memory-estimate>

Before a run builds its buffers, it compares the memory they need with the memory the chosen processor has. Each
module lists the arrays it will allocate in a memory estimate (`base/memory_count.h`). One entry of it gives the
bytes of one item, the number of copies, and which count of the scene, such as the particles or the cell blocks,
gives the number of items. `ComputeMemoryBytes` adds the entries as if every array were alive at once, so the sum is
a peak that never falls below the real need. Its products and sums stop at the largest 64-bit number instead of
wrapping around, so a scene too large to count is reported as too large, never as small. `ReadMemoryAvailable` reads
the total and the free memory of the chosen processor: a reading at one moment, not a promise, since other programs
take and give back memory. An entry also says where its memory lives: in the run's memory, always in CPU memory, or
held by the GPU's driver outside every block, as the stack the driver gives each thread a GPU function can run at
once. Contact's particle visit needs about 12 KB of stack per thread, so on a card that holds 55,296 threads at once
the driver holds about 0.7 GB; `BuildContactBuffers` asks for it when it builds the buffers, so a card too full says so
then, not at the first step. `ReadProcessorDescription` gives the run report the processor's name, the software that
drives it and the software the program was built with, as text the machine reports.

@tab-memory-estimate works a small estimate. An entry's bytes are its item count times its bytes per item times
its copies: 1,000 particles with a position of 24 bytes (three doubles), kept in two copies (the committed state and
the try), give 1,000 × 24 × 2 = 48,000 bytes.

#figure(
  align(left, table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, left, right, right, right, right),
    table.hline(stroke: 0.6pt),
    table.header([*Entry*], [*Counted per*], [*Items*], [*Bytes each*], [*Copies*], [*Bytes*]),
    table.hline(stroke: 0.4pt),
    [positions], [particle], [1,000], [24], [2], [48,000],
    [velocities (two per particle)], [particle], [1,000], [48], [1], [48,000],
    [working buffers], [given count], [256], [4], [1], [1,024],
    table.hline(stroke: 0.4pt),
    [*sum*], [], [], [], [], [*97,024*],
    table.hline(stroke: 0.6pt),
  )),
  caption: [A memory estimate of three entries for a run of 1,000 particles. Each entry gives items × bytes each ×
    copies; the sum is the peak with every array alive at once.],
) <tab-memory-estimate>

=== One block of memory per run <sec-run-memory>

A run does not ask the processor for each of its arrays one by one. It reserves one block of memory per processor
at the start, a `RunMemory` (`base/run_memory.h`), sized by the memory estimate, and builds every buffer it keeps
from that block. One reservation has three gains. Memory cannot fragment, because nothing is freed and asked for
again while the run goes on. On the GPU, NVIDIA documents that `cudaMalloc` makes the whole device wait, so one
allocation at the start replaces hundreds of waits. And the memory the run takes equals the plan: a report can
compare the bytes handed out with the bytes planned, and any difference is a bug of the plan. Here `byte_count`
comes from the memory estimate, as the end of this section shows:

```cpp
std::expected<RunMemory, BufferError> block =
    BuildRunMemory(RunOn::kGpu, byte_count);
std::expected<Buffer<double>, BufferError> buffer =
    BuildBuffer<double>(RunOn::kGpu, size, *block);
```

A buffer built from a block takes a piece of it: the bytes right after the pieces handed out before
(@fig-run-memory). Each piece starts at a multiple of 256 bytes from the start of the block, so a piece takes its
byte count rounded up to a multiple of 256:

$ "piece bytes" = 256 times ceil("byte count" / 256), $

and a byte count of 0 takes nothing. 256 bytes is the alignment the CUDA manual promises for `cudaMalloc`, so a
piece is aligned as a buffer of its own would be. The rule is the same on the CPU, so the bytes of a plan do not
depend on the processor. The block itself starts where its processor puts it: at a multiple of 256 bytes on the
GPU, and on the CPU at a multiple of 64 bytes, the promise of every CPU buffer. The block is filled with zero bytes
once, when it is reserved, and a piece is never handed out twice, so every buffer still starts as zero bytes.

Two rules keep this simple. A piece is never freed alone: destroying a buffer built from a block frees nothing,
and its bytes stay taken until the block goes. The block outlives its pieces: it frees all its memory at once when
it is destroyed, so a buffer must not be used after its block is gone. Each block counts its live pieces, and a
debug build stops the program if a block is destroyed while one is still alive. A release build goes on: the
values of those buffers are gone, but destroying them later is still safe, because the block leaves its small
count behind for them. Moving a buffer or a block moves no memory and keeps the pieces where they are.

A piece that does not fit in what is left of the block fails with `kRunMemoryTooSmall`: nothing is taken and
nothing is written, and the block is unchanged. It is an error, not a broken precondition, because the caller
cannot guarantee it: what fits depends on a plan made elsewhere, and limits raised while the run goes on can
cause it. The run reserves exactly what its estimate gives, so the error usually means the estimate missed an
array.

The bytes to reserve come from the same rounding, written once in `ComputeRunMemoryPieceBytes`. Over the entries
kept in one memory (`MemoryWhere`), `ComputeRunMemoryBytes` adds the copies times the piece bytes of one copy, since
every copy is its own buffer and its own piece. This is a contract for every module: each copy of an entry is
exactly one buffer of items × bytes each. A module that keeps 24 bytes per particle as three buffers of 8 bytes
writes three entries, since three pieces round three times: for 10 particles, 3 × 256 = 768 bytes, not 256. A GPU run
reserves one block on the GPU for the `kRunOn` entries and one on the CPU for the `kCpu` entries;
a CPU run reserves one block for both. Applied to @tab-memory-estimate, the positions take 2 × 24,064 = 48,128
bytes (24,000 rounded up), the velocities 48,128 (48,000 rounded up), and the working buffers 1,024, already a
multiple of 256: 97,280 bytes in all, 256 more than the sum without rounding. Building the four buffers from a
block of 97,280 bytes hands out exactly 97,280 bytes.

#figure(
  run-memory-figure(),
  placement: auto,
  caption: [A block of 2,048 bytes after three buffers of 10, 100 and 3 doubles were built from it. Each piece
    starts at a multiple of 256 bytes and takes its byte count rounded up to 256 (dashed: the rounding). The next
    piece starts at the next free offset, which equals the bytes handed out so far.],
) <fig-run-memory>

= Sums in a fixed order <sec-fixed-order-sums>

Every solver tests whether it has converged with a sum, and every conservation check adds up a total. A computer
rounds the result of each addition of two doubles, so the order of the additions changes the result: in
@sec-conventions, (0.1 + 0.2) + 0.3 and 0.1 + (0.2 + 0.3) differ in the last bit. A CPU loop adds from left to
right. GPU threads finish in an order that changes from run to run. Left alone, the two would give different
bits, and the GPU would not even agree with itself.

So every sum of many doubles goes through one fixed order (the face sums of @sec-fixed-order are the exception), which
depends only on the number of values and their indexes. The values are padded with zeros up to the next power of two and
added in a binary tree (@fig-tree-sum). In ordinary tree words, each node is its left child plus its right child, and
the values are at the bottom of the tree. This paper and the code call a node a pair sum, and its two children its left
side and right side. Each pair sum adds its left side and its right side, left first, and rounds once; a side is a value
or a pair sum of the layer below. Each layer halves the number of sums, so seven values padded to eight take three
layers. The pair sum at the top covers every index and is the result.

#figure(
  tree-sum-figure(),
  placement: auto,
  caption: [The tree over seven values. Each box is labelled with the indexes it covers. Index 7 is padding, a zero
    that is never kept in memory, so the pair sum 6–7 is value 6 plus +0.0. On the GPU each row is one layer, all of
    whose pairs are added at the same time.],
) <fig-tree-sum>

The padding is never written to memory. A pair whose right side covers only padding adds +0.0 to its left side,
because a sum of zeros is +0.0. Adding +0.0 gives back every number unchanged, bit for bit, with one exception:
in IEEE arithmetic −0.0 + 0.0 is +0.0. (A NaN stays NaN, though its bits may change: a signalling NaN comes back
quiet.) So the sum of the single value −0.0 is −0.0, since one value needs no padding and no addition. The sum
of three values −0.0 is +0.0, because the third one is paired with padding.

IEEE 754 defines the rounded result of every addition exactly, and the tree fixes which pairs are added. The CPU and
the GPU therefore give the same bits for these sums, not only the same bits from run to run, unless the result is
NaN, whose bits IEEE 754 leaves open. The dot product, the sum of `first[i] * second[i]`, rounds each product once
before the tree adds it. A fused multiply-add would round a product and the next addition together, so the flags
#box[`-ffp-contract=off`] and, on MSVC, #box[`/fp:precise`] on the CPU and #box[`--fmad=false`] on the GPU forbid
it. The largest magnitude, the largest absolute value, needs no fixed order: picking the larger of two values rounds
nothing. It is NaN when any value is NaN, so a NaN in a solver can never hide behind a comparison.

The order changes the answer. Take the four values 1e16, 1, −1e16 and 1. Near 1e16 the doubles are 2 apart, so
1e16 + 1 lies halfway between two doubles and rounds to 1e16 (a tie goes to the double whose last bit is even).
From left to right, 1e16 + 1 gives 1e16, minus 1e16 gives 0, and plus 1 gives 1. The tree adds the pairs first:
#box[(1e16 + 1) + (−1e16 + 1)] is #box[1e16 + (−1e16)], which is 0. The exact sum is 2. Neither 1 nor 0 is "the
right answer". The point of the tree is that its order is fixed, not that it is more accurate. A tree is chosen
over a left-to-right loop because a GPU can add all the pairs of one layer at the same time, and because the bound
on the rounding error grows with the depth of the tree, about log#sub[2] of the count, rather than with the count.

#procedure(
  [`math::TreeSum(values, count)`, the sum in a fixed order],
  <proc-tree-sum>,
  inputs: [`count` doubles, `values[0]` to `values[count − 1]`.],
  outputs: [Their sum: the same bits on every run and on both processors, unless the result is NaN, whose bits
    IEEE 754 leaves open.],
  ([No values], [If `count` is 0, return +0.0.]),
  ([Add the pairs with real values on the right], [Think of the values as padded with zeros up to the next power of
    two. Every pair sum whose right side covers at least one real value is its left side plus its right side,
    left first, rounded once.]),
  ([Add the pairs with padding on the right], [Every pair sum whose right side covers only padding is its left
    side plus +0.0. This gives the bits that adding the padded zeros one by one would give.]),
  ([Return the top], [Return the pair sum that covers every index. With one value, that is the value itself, and
    no pair is added.]),
)

The steps fix which two sides make each pair sum, not when it is computed. The GPU computes one layer at a time, all
the pairs of a layer at once, and keeps the sums of a layer in temporary GPU memory. That memory belongs to a
`SumBuffers`, working buffers built once for up to a largest count and passed to every sum, so a solver that sums
every iteration allocates nothing. The CPU reads the values once
from left to right and computes each pair sum as soon as its two sides exist. It keeps the left sides that still
wait for their right side, at most one per layer. A count fits in 64 bits, so 64 waiting sums are enough, and the
CPU code needs no memory beyond them, and its sum buffers hold nothing. Both add the same pairs, so both give the
same bits. On the GPU, the dot product writes its products to the sum buffers first and then sums them with the same
steps;
the CPU computes each product as the tree reaches it.

= Ordering that never depends on timing <sec-stable-order>

The grid builder, the particle-to-grid transfer and the batches all put items in order before they add anything:
particles by the cell that holds them, cells by their id, items by the place they write to. Each item gets an
unsigned 64-bit key, and `BuildStableOrder` in `base/stable_order.h` returns the order of the items by ascending
key: `order[i]` is the index of the item at place `i`.

Many items share a key. Two particles in the same cell have the same cell key, and they write to the same faces.
The order in which their contributions are added decides the rounding, so it decides the bits of the face sums
(@sec-fixed-order-sums). A sort that may swap two items with equal keys would let that order change from run to
run, or between the CPU and the GPU. So the sort is stable: items with equal keys keep the order they came in,
which is index order, or the order of a given `previous_order`. Stability also makes two keys easy. Sort by the
minor key first, then sort by the major key with the first order as `previous_order`. Items with equal major keys
then keep their minor order.

The sort works on one digit of the key at a time, a digit being one byte, from the lowest byte up (papers call
this a least-significant-digit radix sort). Each digit takes one counting pass (@fig-stable-order). The pass
counts how many items have each of the 256 digit values. An exclusive prefix sum turns these counts into first
places: the first place of a value is the number of items with a smaller value. Then the pass walks the sequence
from front to back. Each item goes to the first place of its digit plus the number of earlier items with the same
digit. An earlier item therefore always lands before a later item with the same digit, so the pass is stable.
After the pass for the highest byte, the items are in order of their whole key, and ties are still in their
starting order.

#figure(
  stable-order-figure(),
  placement: auto,
  caption: [One counting pass over eight items. The boxes hold item indexes, and the digit of each item is above
    it. The counts per digit, added up from the left, give each digit's first place. Items 0, 3 and 6 share digit 2:
    they fill places 4, 5 and 6 in the order they came in.],
) <fig-stable-order>

#procedure(
  [`BuildStableOrder(keys, count, previous_order, order, buffers)`, the order by key that keeps ties],
  <proc-stable-order>,
  inputs: [`count` keys of 64 bits; optionally `previous_order`, a permutation of the indexes `0` to
    `count − 1`.],
  outputs: [`order`: the indexes by ascending key; equal keys in the order of `previous_order`, or of their
    index.],
  ([Start], [The sequence is `previous_order`, or the indexes `0`, `1`, ..., `count − 1`.]),
  ([Count the digits], [For the current byte of the key, starting with the lowest, count how many items of the
    sequence have each of the 256 digit values.]),
  ([Find the first places], [The exclusive prefix sum of the counts gives the first place of each digit value.]),
  ([Place the items in order], [Walk the sequence from front to back. An item with digit `d` goes to the first
    place of `d` plus the number of earlier items in the sequence with digit `d`. The result is the next
    sequence.]),
  ([Next byte], [Repeat steps 2 to 4 for each of the eight bytes. A byte that is the same for every item may be
    skipped: its pass would leave every item where it is.]),
  ([Return], [The last sequence is the order.]),
)

Only integers take part: counts, places and indexes, never a rounded value. Where an item lands is a formula of
the keys and of the starting sequence, not of which thread finished first. The CPU and the GPU compute the same
formula, so they give the same order, bit for bit, and so does every run. The CPU counts the digits of all eight
bytes in one read of the keys, since a count does not depend on the order of the sequence, and skips the bytes
that are equal for every item. The GPU runs all eight passes; skipping changes nothing, so the results agree.

On the GPU, the sequence is cut into chunks of 1,024 places, and one thread block of 256 threads (the threads of one
GPU launch unit, which can share fast memory and wait for each other) takes one chunk. Thread `d` of the thread block
reads the chunk's digits from front to back and counts the items with digit `d`. A table holds these counts, digit
by digit, and chunk by chunk within a digit. Its exclusive prefix sum gives, for each digit and chunk, the place where
that chunk's first item with that digit lands: all items with a smaller digit come before
it, then the items with the same digit in earlier chunks. Thread `d` then walks its chunk again and places its
items one after another from there. No two threads write the same place, no counter is shared, and no thread's place
depends on when another thread runs.

`ComputeExclusivePrefixSum` is the prefix sum both processors use, also on its own: `sums[i]` is the sum of the
values before index `i`, and `sums[count]` is the total. The arithmetic is exact. The total is computed first, in
64 bits, and a total above 2#super[32] − 1 is reported as an error before anything is written. On the GPU the
values are cut into chunks of 1,024. Each chunk's total goes to a layer above, whose chunks are added up the same
way, until one total is left. Then each layer is turned into running sums from the top down, and each chunk adds
its running sum to the sums of its own values. In-place use is safe, because a thread block reads all values of its
chunk before it writes any sum.

`BuildGroupsByDestination` puts items into groups: `item_order` lists the items of destination 0, then destination
1, and so on, and `first_of_group[d]` is where the group of destination `d` starts. Like the order and the prefix sum,
it takes an `OrderBuffers`, working buffers built once, and allocates nothing. It is one stable order with the
destination as the key, so each group lists its items in ascending index. The start of a group is the number of
items with a smaller destination, so an empty group starts where the next one does.

#procedure(
  [`BuildGroupsByDestination`, items grouped by destination],
  <proc-groups-by-destination>,
  inputs: [`item_count` destinations, each below `destination_count`.],
  outputs: [`item_order`: the items of destination 0, then 1, and so on, each group in ascending index;
    `first_of_group`: where each group starts, `destination_count + 1` entries.],
  fails: [a buffer is too small, or a destination is `destination_count` or more; nothing is written. Every buffer
    on one processor is a precondition, checked in debug builds only.],
  ([Check the buffers], [Each buffer is large enough.]),
  ([Take the order buffers], [The caller's `OrderBuffers`, built for at least `item_count` items.]),
  ([Check the destinations], [Every destination is below `destination_count`, before anything is written.]),
  ([Order the items], [@proc-stable-order with the destination as the key and no previous order.]),
  ([Find the group starts], [The start of group `d` is the number of items whose destination is below `d`. The
    CPU counts each destination and adds the counts up from the left; the GPU searches the destinations in group
    order for the first one not below `d`.]),
)

= Contact with solids <sec-contact>

A particle travels in a straight line during one step. When that line meets a solid, the particle must not go
in. Contact moves one particle for one step and stops it at solid surfaces: it finds the first time the line meets
a solid (the hit), removes the speed into the solid, takes away some sideways speed by friction, and spends the
rest of the step sliding along the surface (the slide). The straight path of one step is the sweep. When contact
cannot answer a step safely it fails with a close call. Some close calls are cured by a shorter step and some are not:
a particle squeezed between solids that already touch it is squeezed at every step length. The failure's
`can_shorter_step_cure` says which: true only for a close call met at a hit after the start of the step, which a step
that ends before the hit does not meet, or whose test reads the time left.

The same code moves particles of every material: liquids, snow, springy solids and gas markers. Only two values
differ between them: the friction number and the plate side a particle may carry. The code has no case for one
material. Contact does not decide how a solid moves from step to step, nor the force on it; it reports, for each
particle, what the solid did to it, and the solids module adds those reports up.

Contact works on both velocities of a particle (@sec-particle-velocities). The sweep follows `velocity.for_this_step`,
since that is the velocity that moves the particle. At a hit both velocities get the response, each with its own
approach speed. In this section, $T$ is the step duration (the same value as $Delta t$), $"tol"$ the contact tolerance,
$d$ the distance from a point to a solid and $g = d - "tol"$ the gap (@tab-notation).

Two functions do the work. `MoveParticle` moves one particle; it lives in a shared header, so the CPU loop and the GPU
thread run the same code (@sec-run-on). `MoveParticles` runs it for every particle of one material in one range of cell
blocks: a CPU loop, or one GPU thread per particle. Particles are independent, so contact adds no floating-point values
across particles, and nothing in it depends on the order in which threads finish. A call first checks itself once:
sizes, pointers, overlapping arrays, the scalars and every solid. Then it visits each particle once, moves it and
writes its outputs. At every hit on one surface, the speeds involved times the time left must stay within $2^40 "tol"$,
the bound that keeps a response's rounding below $"tol"\/64$; otherwise the move is too close to call
(`kMovesTooFastForStep`), and a shorter step cures it. Speeds beyond any scene, a sum of absolute axes above $2^480$
m/s for a velocity or a solid's motion, are bad input. So are coordinates beyond the scale the tolerance was computed
for: on some axis, a particle's start plus its travel at `for_this_step` over the step, or a solid's origin over the
step plus its reach, above $2^40 "tol"$, the premise `MoveParticle`'s rounding bounds rest on. The outputs belong to
the step's try: after a failure their contents are unspecified, and the step discards the whole try. An output may be
its own input array, the same pointer: the end position over the start positions, and `velocity_for_next_step` over
`velocity.for_next_step`. A visit copies its particle's inputs before it writes any output and reads no other index, so
a call in place writes the same bytes as a call with every output apart, on the CPU and on the GPU. Any other shared
byte is bad input, and after a failed call an input written in place is as unspecified as the outputs. When several
particles fail, the one reported is the failing particle with the lowest id, then the lowest index. The CPU loop keeps
it as it goes. The GPU cannot: each thread writes its particle's failure beside the particle, and three short GPU
functions follow the visits: the smallest failing id, then the smallest index among the failing particles with that id,
both atomic integer minima, then that particle's failure. A flag, set by an atomic or, says whether any particle
failed, so no id stands for "none"; the counts are atomic integer sums. Integer minima, an or and integer sums end with
the same values in every order of the threads, so the report is the same on every run and in every launch size; no
floating-point value is summed. The CPU and the GPU give equal discrete results (kinds, solids, faces, counts, errors).
With no turning or spinning solid the floating-point results have the same bits: every formula uses only $+$, $-$,
$times$, $\/$, absolute values and square roots, each correctly rounded on both processors, and neither may fuse a
product into an addition (`-ffp-contract=off`, `/fp:precise`, `--fmad=false`, @sec-conventions). A turning or spinning
solid is posed through a rotation built from sines, whose last bits differ between the processors' libraries, so its
results agree within $f + 2^(-40) |a|$ of the CPU's value $a$, with the floor $f$ a quarter of the contact tolerance
for positions, $2^(-40)$ times the largest input speed for velocities, and $2^(-40)$ for hit fractions and normals.

Most particles are far from most solids, so the cost of a move is mostly its reads of the solids. The start's depth
check reads each solid once. A solid whose distance there is above the particle's reach $R$ (its travel at the start's
velocity plus one move off one near solid at the start and one in the settle), plus how far the solid's distance can
fall in the step, plus $4 "tol"$, cannot come within any window a phase reads, and the move leaves it out of its other
reads. The distance falls by at most $|bold(v)_"lin"| T$ plus the chord of the solid's turn, $min(|bold(omega)| T, 2)$,
times an arm: the half diagonal for a box or a cylinder, none for a sphere, the particle's distance to the origin for a
flat solid or a plate. A turning box's distance is its largest distance to a face plane, which a turn moves by the
particle's arm, not the box's; it is at least the true distance over $sqrt(3)$, so the box's window counts twice. The
particle's distance from the start plus the travel still to come is checked against $R$ before every sweep and before
the settle, and a move off the start longer than one move off one near solid reads them all as well; past either, every
solid is read again. In the sweeps the move allowance alone keeps the distance above the largest window; the $4 "tol"$
carries the bound at the settle and the end check, and the box's double count is needed only by the stepping search of a
turning box. Phase by phase, a solid left out is above every window a phase reads, with room for the rounding of a
distance ($"tol"\/128$) and of a closed form's hit (about $0.013 "tol"$, a first-order estimate under `MoveParticle`'s
premise that every coordinate is within $2^40 "tol"$). That the answers are the same bits as with every solid read is
measured, not proved: on 40,240 test scenes and 71.7 million generated ones, none differs. A particle far from 32 solids
costs one read of each instead of three.

== Solid shapes <sec-solid-shapes>

A solid is a shape with its own axes. Its pose is an origin $bold(o)$, in metres, and a rotation $A$ whose columns
are the solid's own x, y and z axes written in world coordinates. The pose is given at the start of the step. The
motion is constant during the step: a linear velocity $bold(v)_"lin"$ of the origin, in m/s, and an angular velocity
$bold(omega)$ about the origin, in rad/s, whose direction is the axis of the turn and whose length is its rate.
After `elapsed` seconds $t$,

$ bold(o)(t) = bold(o) + bold(v)_"lin" t, quad A(t) = "Rot"(bold(omega) t) A, $

where $"Rot"(bold(r))$ turns by $|bold(r)|$ radians about $bold(r)$ (`math::Rotation`). The velocity of the solid's
surface at a world point $bold(x)$, the solid velocity, is that of a point fixed to the solid:

$ bold(u) = bold(v)_"lin" + bold(omega) times (bold(x) - bold(o)(t)). $

For example, a solid with linear velocity (1, 0, 0) m/s and angular velocity (0, 0, 2) rad/s, origin at
(0, 0, 0), moves at (1, 0, 0) + (0, 0, 2) × (0, 3, 0) = (−5, 0, 0) m/s at the point (0, 3, 0).

Each solid also carries a stable nonzero `solid_id`, unique in the scene, a `friction_scale` that multiplies the
particle's friction at this solid (1 by default, 0 for a smooth solid), and `reports_reaction`, true for driven and
free solids, whose motion the liquid's push matters for. The solids arrive in an array in ascending `solid_id`,
and contact visits them in that order.

Six shapes exist (@fig-solid-shapes, @fig-round-solids). Each is described in its own axes, with $bold(p) = A^T
(bold(x) - bold(o))$ the point in those axes:

/ Flat solid: fills $p_z <= 0$. It is given by a point on its surface and its `normal_out_of_solid`. Its own z axis is
  the normal, and its own x axis is the cross product of the world axis on which the normal has its smallest part (the
  first in x, y, z order on a tie) with the normal, normalised; a plate builds its axes the same way. Its one face is
  `kHighZ`.
/ Plate: fills $|p_z| <= "half_thickness"$, unbounded sideways. Its `normal` points to its `kAlongNormal` side, and its
  `kHighZ` face is on that side; the `kLowZ` face looks to the `kAgainstNormal` side. A thin solid of finite size is a
  box, which has no sides in this sense.
/ Box: fills $|p_x| <= "half_size"_x$, $|p_y| <= "half_size"_y$ and $|p_z| <= "half_size"_z$. Its six faces are
  `kLowX`, `kHighX`, `kLowY`, `kHighY`, `kLowZ` and `kHighZ`, named in its own axes.
/ Sphere: given by its `center` and `radius`, it fills $|bold(p)| <= "radius"$; its origin is its centre
  $bold(c)$ (@sec-round-solids).
/ Cylinder: a finite solid cylinder given by its `center`, its `axis` (a unit vector), its `radius` and its
  `half_height`. Its origin is its centre and its own z axis is its `axis`, the other two built as a plate builds
  them from its normal. With $rho = sqrt(p_x^2 + p_y^2)$, the distance from that axis, it fills $rho <= "radius"$
  and $|p_z| <= "half_height"$. Its round surface is the wall, its two flat ends are the caps, and the circles where
  they meet are the rims (@sec-round-solids).
/ Domain box: the box the particles live in. It is fixed and aligned with the world axes; the particles are
  inside. Each closed side is an unbounded flat face whose normal points into the box. Its sides carry the Blender
  names of @sec-conventions: left (−X, `kLowX`), right (+X, `kHighX`), front (−Y, `kLowY`), back (+Y, `kHighY`),
  bottom (−Z, `kLowZ`) and top (+Z, `kHighZ`). By default every side is closed except the top. A particle that
  leaves through an open side is removed by the particles module at the start of the next step, not by contact.

#figure(
  solid-shapes-figure(),
  placement: auto,
  caption: [The four shapes with flat faces, each cut by the x–z plane of its own axes. Every shape is described
    in its own axes, so one formula per shape serves any position and turn. The plate has two sides, and the
    domain box keeps its particles inside, with Blender's names on its sides. The sphere and the cylinder are drawn
    in @fig-round-solids.],
) <fig-solid-shapes>

The distance $d$ from a point to a solid is positive outside the solid and negative inside. Per shape with flat
faces, with $sigma = -1$ for a low side and $+1$ for a high side of the domain box:

$
  d = cases(
    p_z & "flat solid",
    |p_z| - "half_thickness" & "plate",
    max_(k in {x, y, z}) (|p_k| - "half_size"_k) & "box",
    min_("closed sides") ("half_size"_k - sigma p_k) & "domain box",
  )
$ <eq:solid-distance>

where a domain box's origin is its centre and its half size is half its extent. The sphere and the cylinder use their
true distance to the surface (@eq:sphere-distance, @eq:cylinder-distance). The normal, `normal_out_of_solid`, belongs to
the face that gives $d$, written back in world axes with $A$. A flat solid's normal is its own +z. A plate's is +z with
face `kHighZ` when $p_z >= 0$, else −z with `kLowZ`. A box's face is the one on the axis that gives the maximum: the low
face when $p_k <= 0$, else the high one. A domain box's face is the closed side that gives the minimum, with its normal
pointing into the box. The face order is `kLowX`, `kHighX`, `kLowY`, `kHighY`, `kLowZ`, `kHighZ`, `kCurved`, `kLowRim`,
`kHighRim`. When two faces of a box or a domain box give the same value, the first in that order is taken; so a box's
middle plane $p_k = 0$ gives its low face. Two other shapes settle their ties by their own rules instead: a plate and a
cylinder's caps take `kHighZ` on their middle plane $p_z = 0$ (the rule above and @sec-round-solids), and a tie inside a
cylinder goes to its wall.

A box's $d$ is its largest distance to a face plane, negative behind the plane, not the straight-line distance to its
surface. The two agree everywhere except outside an edge or a corner, where $d$ is smaller. For a box with half sizes
(1, 1, 1) at the origin, the point (3, 0, 0) is at $d = 2$ from face `kHighX` with normal (1, 0, 0); the point (0.9, 0,
0.5) is inside at $d = -0.1$, again from `kHighX`; the point (−2, −2, 0) is at $d = 1$ from two faces at once, and the
tie gives `kLowX`. For a domain box from (0, 0, 0) to (1, 1, 1) with an open top, the point (0.5, 0.5, 0.95) is at $d =
0.5$: four sides tie and left wins. With the top closed it would be at 0.05 from the top.

=== The two sides of a plate <sec-plate-sides>

A plate is thin, often thinner than a cell. Particles on its two sides must stay on their own side, even when the
grid around them cannot tell the sides apart; papers on moving thin solids keep the two sides apart in the same way
[3]. A point is on the `kAlongNormal` side when $p_z > "half_thickness"$, on the `kAgainstNormal` side when $p_z <
-"half_thickness"$, and on no side inside the thickness (`FindSolidSide`). A particle can be committed to one side
of one plate, `PlateSide { plate_id, side }`: an identity, not a number to compute with. Two particles may exchange
values through the grid only when their plate sides are equal (`same_side`).

For a particle committed to side $s_"plate"$ ($+1$ along the normal, $-1$ against it), contact treats that plate as
the half space on its side:

$ d = s_"plate" p_z - "half_thickness", $

with face `kHighZ` for `kAlongNormal` and `kLowZ` for `kAgainstNormal`. This one distance is used when the start is
classified, in the sweep, when the particle settles and in the end check. A committed particle that starts inside the
thickness is therefore pushed out to its own side, never through to the other one. For a plate of half thickness 0.01 m
and a `start_overlap_tolerance` of 0.05 m (the tests' values), a particle committed to `kAlongNormal` at $p_z = -0.001$
m is at $d = -0.011$ m and goes to $p_z = 0.01 + "tol"$; an uncommitted particle at the same place is nearer to `kLowZ`
and goes to $p_z = -(0.01 + "tol")$. A committed particle more than $"tol"$ beyond the other face, $s_"plate" p_z <
-("half_thickness" + "tol")$, is on the wrong side of its plate, an error. This is checked before the depth inside the
half space: a particle on the other side is not inside its half space but on the wrong side, and the error says so. A
`plate_id` that names no plate among the solids is a bad input.

=== Checks before the step <sec-checks-before-step>

`CheckSolid` checks one solid: finite values and a step duration $T > 0$; axes that form a rotation, each column a unit
vector up to a squared length within $2^(-40)$ of 1, each pair of columns at right angles up to a dot product of at most
$2^(-40)$ in absolute value, and a positive determinant, so the axes are not a mirror image; positive sizes, with a
sphere's three half sizes equal and a cylinder's first two equal (both are stored in `half_size`: the radius three times
for a sphere, the radius twice and the half height for a cylinder); a nonzero id; a `friction_scale` of zero or more; a
domain box that does not move, keeps exactly the world axes ($A = I$) and has at least one closed side; and a turn of at
most a quarter turn during the step, $|bold(omega)| T <= pi\/2$. A larger turn asks for a shorter step. For the sphere,
the cylinder, the flat solid and the plate only the turn that changes the shape counts (@sec-round-solids,
@sec-first-hit): a sphere never fails this check, a cylinder may spin about its own axis at any rate, and a flat solid
or a plate about its normal. The step calls it once per step for every solid; `MoveParticle` trusts that call and does
not repeat it.

=== The nearest solid surface <sec-nearest-solid-surface>

Other modules need the velocity of the solid surface nearest a point, for example where the grid meets a solid.
`ComputeSolidVelocitySample` gives it: it poses every solid `elapsed` seconds into the step, reads the distance $d$ and
the normal $bold(n)$ of @eq:solid-distance at the point, and keeps the smallest distance; equal distances keep the
solid that comes first in the array. A surface farther than the caller's search distance gives no solid. Otherwise the
sample holds the solid's index, $d$, $bold(n)$, the side of a plate the point is on, and the solid velocity $bold(u)$
at $bold(x) - d bold(n)$: the nearest point of the surface, except outside a box's edge or corner, where it is the
point on the face plane that gives $d$. For a box with half sizes (1, 1, 1) at the origin turning at (0, 0, 1) rad/s
and the point (3, 0, 0) with a search distance of 5 m: $d = 2$, $bold(n) = (1, 0, 0)$, the surface point (1, 0, 0) and
$bold(u) = (0, 1, 0)$ m/s; with a search distance of 1.5 m, no solid (the code's own example). Contact itself does
not use it: a moving particle reads every solid near it.

== The contact tolerance <sec-contact-tolerance>

A computer evaluates $d$ with rounding. A particle placed exactly on a surface, at $d = 0$, may later be computed
at $d = -10^(-17)$ m by another module with its own order of operations, and so be found inside the solid. The
proof of concept guarded against this with error bounds around every sign and by moving velocities by one
representable step. This code uses one length instead, the contact tolerance:

$ "tol" = 2^(-30) w_"min" + 2^(-40) L $ <eq:contact-tolerance>

where $L$, the `largest_coordinate`, is the largest $|x|$, $|y|$ or $|z|$ a solid origin takes during the step, plus
each solid's reach from its origin, and $w_"min"$, the `smallest_cell_width`, is the width of the smallest cell of the
grid (`ComputeContactScale`, `ComputeContactTolerance`). The reach is the length of the half size of a box, a sphere, a
cylinder or the domain box; the domain box lets the particles' extent count, since every particle is inside it.

Why $2^(-40)$: write $epsilon = 2^(-52)$ for the machine epsilon, the gap between 1 and the next double. Computing $d$
takes a subtraction of the origin, a rotation made of three-term dot products and the shape's own formula. Together they
misplace $d$ by at most about $32 epsilon L$. A hit is placed about as finely: to first order the closed forms of
@sec-round-solids put it within $14 epsilon M + 3 epsilon L$, $M$ the largest own coordinate along the path, at most
$"tol"\/64$ when every coordinate is within $2^40 "tol"$ (@eq:sphere-discriminant). That premise is `MoveParticle`'s
Requires: the check below tests thickness only, and only the $2^(-40)$ share of the tolerance, with the particles inside
$L$ as a domain box keeps them, gives it. The relative term $2^(-40)$ is $4096 epsilon = 128 times 32 epsilon$, so
$"tol"$ is at least 128 times that error. The term in the cell width keeps $"tol"$ positive for a scene at the origin.

A worked example, with numbers of this paper's own: in a scene whose largest coordinate is 10 m and whose
smallest cell is 0.01 m wide, $"tol" = 9.31 times 10^(-12) + 9.09 times 10^(-12) = 1.84 times 10^(-11)$ m. The
rounding of $d$ is at most about $7.1 times 10^(-14)$ m, 259 times smaller. Every feature must be at least $1024
"tol" = 1.88 times 10^(-8)$ m thick.

Three rules use the tolerance (@fig-contact-tolerance):

+ *The particle keeps a rest gap.* Every sweep runs against the solid grown by $"tol"$: a hit is the moment $d =
  "tol"$, and a particle in contact rests at $d = "tol"$, never at $d = 0$. Any later evaluation of $d$, by any
  module with its own rounding, is therefore positive. This is what that one-step move guaranteed.
+ *The end is checked.* After the move, every solid must be at $d >= "tol"\/2$ at the pose of the end of the
  step. Otherwise the call fails with "too close to call, ends too close to a solid", and the step is tried again
  shorter.
+ *The scale is checked.* `CheckContactTolerance` fails with "solid too thin" unless $1024 "tol"$ is at most the
  thinnest solid and at most the smallest cell width. The thinnest solid is the smallest of the plate
  thicknesses, the box and domain box widths (twice the smallest half size), the sphere diameters and the
  cylinder diameters and heights, or the cell width when there is none of these. Since $1024 times 2^(-40) =
  2^(-30)$, this fails only for a feature about $10^9$ times smaller than its distance from the origin. The
  tolerance is never enlarged to make contact pass: a scene it cannot protect fails the check.

For a scene with a plate of half thickness 0.002 m and a box of half sizes (1, 2, 3) at (10, 0, 0), the thinnest
solid is 0.004 m and the largest coordinate is $10 + |(1, 2, 3)| = 13.74$ m.

#figure(
  contact-tolerance-figure(),
  placement: auto,
  caption: [A zoom on a solid surface, not to scale. The rest gap at $d = "tol"$ lies far outside the band where
    rounding can misplace the surface, and the end check at $"tol"\/2$ still does. On the right, the thinnest
    plate the tolerance protects: 1024 tolerances thick.],
) <fig-contact-tolerance>

A second length is the user's: `start_overlap_tolerance`, 0 by default, says how deep a particle may start inside
a solid before that is an error.

== Finding the first hit <sec-first-hit>

`FindFirstHit` takes a straight path $bold(x)(t) = bold(x)_0 + bold(v) t$ for $0 <= t <= "duration"$, with $bold(v)$ the
particle's `velocity.for_this_step`, and finds the first time it comes within $"tol"$ of a solid: the first time the gap
$g = d - "tol"$ reaches zero. The solids are sampled $t_0 + t$ seconds into the step, where $t_0$ (`start_elapsed`) is
the part of the step already used. It returns the time, the solid's index in the array and the distance, normal and face
at the hit, or no solid when the path is free. @proc-find-first-hit lists the steps; this part explains them.

=== A solid that does not turn <sec-not-turning>

A box turns when its angular velocity is not exactly (0, 0, 0). A flat solid or a plate turns when the part of its
angular velocity across its normal, $bold(omega) - (bold(omega) dot bold(e)_z) bold(e)_z$ with $bold(e)_z$ the normal,
is longer than $2^(-46) |bold(omega)|$: both are unbounded sideways, so a spin about the normal leaves the shape as it
is, and a part across that short is the rounding a spin about a tilted normal leaves, not a turn. Such a part keeps the
normal within $2 times 2^(-46)$ of its start however far the solid spins, so the face moves by less than $"tol"\/8$ at
any point within $2 sqrt(3) L$ of its origin, $L$ the largest coordinate of the contact scale (`kNegligibleTurnShare`;
the proof is in the code). The spin still moves the surface, and friction feels it through the solid velocity. A sphere
never counts as turning, and a cylinder only when its axis tilts (@sec-round-solids). One that does not turn only
translates, so each of its face planes moves at $bold(v)_"lin"$, and the gap to a face changes linearly with time:

$
  g_"face" (t) = g_"face" (0) + "rate" times t, quad "rate" = bold(n) dot (bold(v) - bold(v)_"lin"), \
  t_"hit" = (g_"face" (0)) / (-"rate") quad "when rate" < 0
$ <eq:hit-time>

A flat solid has one face, and each closed side of a domain box is its own flat face: the path hits it at
$t_"hit"$ when $g(0) > 0$, $"rate" < 0$ and $t_"hit" <= "duration"$. For example (the example of the code's
documentation), a flat solid with surface at $x = 1$ and normal (−1, 0, 0), and a particle at $x = 0.9$ moving at
+1 m/s for $T = 0.2$ s: $g(0) = 0.1 - "tol"$ and $"rate" = -1$ m/s, so the hit is at $0.1 - "tol"$ s, the
fraction $(0.1 - "tol")\/0.2$ of the step, and the particle ends at $x = 1 - "tol"$ with speed 0 and an approach
speed of −1 m/s. With the tolerance $2^(-30)$ m that the tests use, the fraction is $0.5 - 5 "tol" approx
0.4999999953$.

A plate and a box are convex: the path is inside the grown solid exactly while it is behind every face plane at
once. Each face with $g_"face" (0) > 0$ and $"rate" < 0$ is entered at $g_"face" (0)\/(-"rate")$; the
entry time is the largest of these, or 0 when there is none. Each face with $g_"face" (0) <= 0$ and $"rate" > 0$ is
left at $-g_"face" (0)\/"rate"$; the exit time is the smallest of these. A face with $g_"face" (0) > 0$
and $"rate" >= 0$ is never reached, so there is no hit. Otherwise the path hits when entry $<=$ exit and entry
$<=$ duration. The face reported is the one entered last, the one that gives the entry time; equal entry times keep
the first face in face order. For a box of half size 0.5 m at the origin and a path from (−1, 0.1, 0.2) at
(2, 0, 0) m/s, face `kLowX` gives entry $(0.5 - "tol")\/2$ s, face `kHighX` gives exit $(1.5 + "tol")\/2$ s,
and the y and z faces are neither entered nor left: the hit is at $0.25 - "tol"\/2$ s on `kLowX`. A plate seen by a
particle committed to one of its sides is a single face (@sec-solid-shapes). A sphere and a cylinder have closed
forms of their own, in @sec-round-solids.

=== A particle resting on a surface <sec-touching-rule>

After every hit the particle sits on the surface at $d = "tol"$ and is swept again for the rest of the step. If that
surface counted as hit again at once, every slide would end after a few steps in "too many hits". So the surface a
particle rests on is treated apart, by the touching rule: when the start's gap $g(0)$ is in $[-"tol", 0]$ for the
surface that gives $d$, that surface is not hit when $"rate" times "duration" >= -"tol"$, and it is hit at $t = 0$
otherwise. The surface that gives $d$ is: for a plate or a box, the face whose plane gives the largest distance; for a
flat solid or a closed side of a domain box, its one face. The reason: the solid lies entirely behind that face plane
(true for a plane, a convex solid and a domain side alike), so the gap along the path is at least $g(0) + "rate" times t
>= g(0) - "tol"$. `MoveParticle` starts every sweep at $d = "tol"$ (a hit or the start move put it there, a rim hit
within $"tol"\/1024$ of it), so $g(0) = 0$ and the path never goes below $d = 0$; the part of the window below 0 only
absorbs rounding. A sphere and a cylinder follow the same rule at the nearest point of their surface
(@sec-round-solids). The touching rule belongs to the closed forms of a solid that does not turn; a turning solid has
none (next part). A start deeper than $"tol"$ inside the grown solid, $g(0) < -"tol"$, is hit at $t = 0$; `MoveParticle`
never sweeps from there. For a flat solid with surface at $z = 0$, a particle at $z = "tol"$ moving at $(5, 0,
-"tol"\/4)$ m/s for 1 s slides freely; at (5, 0, −1) m/s it hits at 0.

A convex solid also lies behind surfaces that do not give the distance, its *bounding surfaces*: each face plane of a
box but the one that gives the distance, a cylinder's wall taken as unbounded along its axis, and the plane of each cap.
A start *rests* on one of them (for a cylinder, beside its rim, where neither wall nor cap gives the distance) when its
gap $g_b$ to it is in $[-"tol"\/8, "tol"\/16]$ and the path sinks toward it by at most $"tol"\/64$ during the sweep,
$dot(g)_b times "duration" >= -"tol"\/64$; the sweep is then free of the whole solid. It is safe for the reason the
touching rule is: the solid's distance is at least $g_b + "tol"$ at every point, and along the path $g_b$ is at least
$g_b (0) + dot(g)_b t$ (a plane's gap is linear in time, the distance from an axis convex), so a resting sweep stays at
least $"tol" - "tol"\/8 - "tol"\/64 = 55\/64 "tol"$ from the solid; the settle lifts it back to the rest gap. Below,
$"tol"\/8$ holds a particle that the settle left within $"tol"\/128$ of the rest gap and a response brought up to
$"tol"\/16$ nearer; above, $"tol"\/16$ is the touched window; the sink, $"tol"\/64$, is what a response may leave. What
it gives up: a path the true distance would stop up to $9\/64 "tol"$ inside the rest gap is not hit, and a ledge lower
than $"tol"\/8$ between two solids is not seen. It lets a particle cross the seam of two flush solids. Two drums of one
radius stacked on one axis: a particle sliding down the upper drum's wall at the rest gap reaches the lower drum beside
its rim, rests on the lower wall's unbounded surface, and keeps $(0, 0, -1)$ m/s bit for bit; read by the true distance
alone it would graze the lower rim at exactly $d = "tol"$ and be turned by the rim's normal there. A puck set flush in a
floor: a particle sliding along the floor at the rest gap onto it rests on the plane of its top and keeps its velocity.
Two boxes stacked into one side, two boxes side by side in one floor and a box set flush in a floor are the same seam
with flat faces: as the face gap of the next box's coplanar face is rounding of either sign, without the rule the path
counted as behind that plane, crossed the next box's side plane and stopped dead; resting on it, it keeps its velocity
(the tests' numbers). A box's grown edges stay sharp: a path that clips an edge without coming within $"tol"$ of the box
in a straight line is still hit, with a face normal, and a step up between two such boxes of $"tol"\/8$ to $"tol"$ still
stops a particle; rounding them is a change of the box's distance, not of this rule. A known choice of the order below:
a particle on the last $"tol"\/8$ of a box's grown top, its centre at least $7\/8 "tol"$ beyond the real edge, rests on
the side plane and falls past the box, where the top held it before.

After the first response of a step every solid gets a stricter form of the rule. After a hit the particle stands at $d =
"tol"$ only up to rounding, within $"tol"\/64$ either side, and the response leaves an approach of a few rounding
units along every normal (@sec-contact-response). With the rule above such a start would count as outside, and the
closed form would hit the same solid again from two rounding-sized numbers. So `MoveParticle` passes the sweep whether a
response was made in the step and the largest bound $b$ of the approach the responses so far may have left, one number
per velocity, each computed from the velocity its response received. For every solid that does not turn, on every
surface of it, a start gap up to $"tol"\/16$ then counts as resting, and the solid is hit at $t = 0$ only when $"rate" <
-b$, a real approach; otherwise the path is free of it. Why every solid, with no list of the solids met: a sweep after a
response starts where that response was made, and a solid whose start gap is within the window was within $"tol" +
"tol"\/16$ there, so it was an active surface of that response (@sec-contact-response), which left its approach within
the response's bound, at most $b$. The touching rule reads that approach by the same expressions as the response, for
every shape: the normal of the solid's distance in world axes at the same point and pose (a sphere's and a cylinder's
too), the solid velocity $bold(u)$ at the particle, and the surface the sweep hit listed with the hit's own distance,
which is that same function there. So its rate is minus the response's own target, bit for bit, and no curvature enters:
the normal is read where the response read it, not where the particle slid to. A solid outside the window takes the
closed form. One exception, a hit and not a miss: a surface whose normal agrees with another's within $2^(-40)$ but not
bit for bit, in a change that uses a third direction, is missed by up to $2^(-40)$ of the change, which the sweep reads
as an approach and hits at 0. The bound is carried, not recomputed: its derivation (@sec-contact-response) proves it
from the velocity the response received, and a bound from the returned velocity can be far smaller than what is left,
for example after a slip just below the stick limit. What it costs: a free path may still approach at up to $b$, and $b$
grows with later responses. Each response $j$ requires or checks $b_j t_"left, j" <= "tol"\/64$ at its own time. Between
two responses the largest bound is one of an earlier response, whose time left was longer, so each stretch adds at most
$"tol"\/64$, and the at most four responses of a step add at most $"tol"\/16$. That bound, not $d >= 0$, is what is
proved: before the first response the plain rule lets a path from the rest gap sink by less than $"tol"$, so it ends at
$d >= 0$, on the surface at worst, and the touched stretches after a later response may then take it up to $"tol"\/16$
past that surface, which the settle lifts back. At the extreme of the requirement below, a non-committed plate thinner
than $"tol"\/8$ could have its middle passed, and one thinner than $"tol"\/16$ be passed through; neither has been
constructed nor proved impossible. With $b = 2^(-46) A$, $A$ the sum of the absolute axes of the speeds involved, that
is $A t_"left" <= 2^40 "tol"$, true whenever those speeds over one step stay within the largest coordinate. Nothing
skips a solid: a start farther than $"tol"\/16$ takes the closed form, a real approach is a hit, and a turning solid
keeps no touching rule. For the fixed flat solid with normal (0.6, 0, 0.8) through the origin and a particle from
(0.125, 0, 0.125) at (−2, 0, −2) m/s for 0.5 s (this paper's numbers), the hit position is $2.8 times 10^(-18)$ m
outside the rest gap and the response's approach is $-2^(-55)$ m/s: the solid is not hit again.

A sweep and a response must read a solid alike also where its bounding surfaces free the sweep. A point is *level with*
a bounding surface when its gap to it is in the window above, $[-"tol"\/8, "tol"\/16]$, the gap alone, whatever the
velocity; the particle passes a solid *at a bounding surface's level* when it is level with one that does not give the
solid's distance. Such a solid is no active surface of a response, at the start or at a hit on another solid, unless the
sweep hit it: its distance there is a rim whose normal leans across a seam, and the sweep is free of the solid while the
particle rests at that level. Not the bounding surface in its place: beside a lone solid it has nothing under it, and
would hold up a particle that should fall. And the sweep tries the bounding surfaces before the touching rule on the
distance, whatever the sign of the distance's gap, since after a response the touched rule would read an approach to
that rim at a start the bounding surface frees. A solid left out whose sweep does not rest meets the touching rule on
its distance: after a response it is hit at 0 for any approach beyond the bound $b$, one more hit, listed as the surface
hit; before any response the plain rule frees a path that sinks less than $"tol"$ into the distance's face, so such an
approach, at a rim's rest gap or a box's edge strip, gets no response and records no reaction in the step, a known
choice. At a start within rounding of the rest gap the sign of the computed gap decides: a distance a hair above $"tol"$
counts as outside, and the closed form hits it at once (the rim search within $"tol"\/1024$, at 0); at or below $"tol"$
the plain rule frees it. What is guaranteed either way is the position: from the rest gap a sink below $"tol"$ keeps $d
>= 0$ along the path (a sink of $0.999 "tol"$ ends $0.001 "tol"$ away), the path never enters the solid, and the settle
lifts the particle to $"tol"$, so the end check holds. Two drums of one radius stacked on one axis and a step that
starts $3\/16 "tol"$ above the seam at the wall's rest gap, $1.017 "tol"$ from the lower rim: the step keeps $(0, 0,
-1)$ m/s bit for bit, where a response on the rim turned it to $(0.181, 0, -0.966)$ m/s. A box set flush in a floor and
a step that starts $33\/32 "tol"$ beyond the seam at the floor's rest gap: the box's distance there is its side face's
plane continued above the top, $1.03 "tol"$ away while its edge is $1.43 "tol"$ away; the active surfaces are the
floor's alone, and the step keeps its velocity, where a response on that plane stopped it dead (the tests' numbers).

=== A turning solid <sec-turning-solid>

A turning solid's gap is not linear in time, and its faces do not keep their direction. Contact steps toward it
instead (citation needed). The gap cannot shrink faster than

$ "bound" = |bold(v) - bold(v)_"lin"| + |bold(omega)| times r_"max", $

where $r_"max"$ is the larger distance from the path to the solid's origin at the two ends of the sweep. In the
solid's own axes the particle moves at $bold(v) - bold(v)_"lin" - bold(omega) times (bold(x) - bold(o))$, whose
length is at most the bound, and a distance changes no faster than the point it is measured from. The particle's
distance to the moving origin is largest at one end of the sweep, because both move in straight lines. Starting at
$t = 0$, the first-order search repeats $t <- t + g(t)\/"bound"$. Each advance is safe: in that time the gap shrinks
by at most $g(t)$, so the path never passes through the solid between two samples. The proof of concept bracketed
the time by bisection over a stack of intervals; stepping forward needs neither. This first-order advance is the
floor of the search, and the whole of it for a shape whose distance is not convex.

Alone, the first-order advance is slow: it closes the gap by the share rate / bound of it, rate the speed at which
the gap really closes, so it needs about $ln(4 g\/"tol") times "bound"\/"rate"$ advances, and a face that turns onto
a particle at a small share of the bound runs out of them. When the solid's distance is convex in its own axes, the
search also uses how fast the gap is closing. That holds for every turning shape here: a flat solid's $p_z$, a
plate's $|p_z| - "half_thickness"$ or a committed plate's $s p_z - "half_thickness"$, a box's $max_k (|p_k| -
"half_size"_k)$ and a cylinder's true distance. At a sample $t$ with gap $g$, normal $bold(n)$ and the surface
velocity $bold(u)(bold(x)) = bold(v)_"lin" + bold(omega) times (bold(x) - bold(o))$, the gap rate is $dot(g) =
bold(n) dot (bold(v) - bold(u)(bold(x)))$, and the gap curvature bound

$ K = |bold(omega)| (2 |bold(v) - bold(v)_"lin"| + |bold(omega)| r_"max") $

bounds how fast that rate changes. Three facts make $g(t + s) >= g + dot(g) s - K s^2\/2$ for every $s$. First, the
distance is convex in the own point $bold(p)$, and the normal it reports, written in own axes, is a subgradient of
it, so $d(bold(p)(t + s)) >= d(bold(p)(t)) + bold(n)_"own" dot (bold(p)(t + s) - bold(p)(t))$: at a box's edge or
corner the reported face is one of the largest, on a box's middle plane $p_k = 0$ or a plate's middle plane the
reported side lies in $[-1, 1]$, the subgradients of $|dot|$ at 0, and at a cylinder's rim the normal is the gradient
of the true distance. Second, with $bold(omega)$ constant in the step, the own point's acceleration is $bold(p)'' =
A^T (-2 bold(omega) times (bold(v) - bold(v)_"lin") + bold(omega) times (bold(omega) times (bold(x) - bold(o))))$,
the terms papers call Coriolis and centripetal, of length at most $K$ while $|bold(x) - bold(o)| <= r_"max"$, which
holds over the whole sweep; no small-angle step is taken, so this holds up to a quarter turn and beyond. Third,
$bold(n)_"own" dot bold(p)' = dot(g)$. The second-order advance is the positive root of that lower model, written
so that nothing cancels:

$
  s = (2 g) / (sqrt(dot(g)^2 + 2 K g) - dot(g)) quad "when" dot(g) <= 0, \
  s = (dot(g) + sqrt(dot(g)^2 + 2 K g)) / K quad "when" dot(g) > 0,
$ <eq:second-order-advance>

and $K = 0$ with $dot(g) >= 0$ is a gap that cannot shrink: the path is free. The search takes the larger of the two
advances; both are safe, so the larger is too. Both ends of $r_"max"$ count: a $K$ built from the start's distance
alone let an advance carry a particle 3.8 cm into a quarter-turn arm along which it moved outward, and one built from
the end's distance alone 1.8 mm into its end face. The domain box's distance, the smallest gap to its sides, is not
convex, and neither is a mesh's: one wall's model says nothing about the next, and a turning room searched with the
second-order advance passed a side on 27.5 % of measured paths. Such a shape keeps the first-order advance alone
(`HasConvexDistance`). The rounding margin is the first-order one: the distance is off by at most $"tol"\/128$, and
$dot(g)$, $K$ and the root carry relative rounding only, so the path stays farther than $"tol" - "tol"\/64$ before
the hit.

The search stops with a hit when $g(t) <= "tol"\/4$, and with no hit when $t >= "duration"$. More than 128 advances
(`kMaxAdvanceCount`) is "too close to call, hover near a turning solid", and the step is tried again shorter. With
the second-order advance this is rare: it remains for a path that hovers near the solid or grazes it, with almost no
motion along its normal (a graze is the same thing near the tangent point), where each advance is only about $sqrt(2
g\/K)$. A particle at rest $2^(-17)$ m above the top face of a box of half size 0.5 m turning at (0, 0, 1) rad/s, on its
turn axis, never gets closer, but needs 182 advances to reach the end of a 1 s sweep. On the generated paths of the
tests, 30,000 sweeps toward turning boxes, plates, flat solids, cylinders, a quarter-turn arm and a paddle, there was no
close call. A box that turns uses this search, and so do a flat solid or a plate that turns about an axis across its
normal and a cylinder whose axis tilts; a sphere, a cylinder that only spins about its own axis, and a flat solid or a
plate that only spins about its normal keep their closed forms (@sec-round-solids).

The touching rule does not apply to a turning solid. A particle resting on one, at $d = "tol"$, starts with $g(0)
= 0 <= "tol"\/4$ and is hit at $t = 0$ in every step; the response and the carry in the solid's axes
(@sec-contact-response) then take it with the solid for the rest of the step. This is intended: the face it rests
on is turning, so the plane argument of the touching rule does not hold, and carrying the particle in the solid's
axes is what keeps it on the face.

Nor does the argument that keeps a touched solid from being hit again. For a solid that does not turn, the sweep after a
response reads the rate the response targeted, bit for bit, at the same point and pose. Toward a turning solid the
surface velocity at the particle, $bold(v)_"lin" + bold(omega) times bold(r)$, changes as the particle slides, and the
normal turns, so a rate read where a sweep starts says nothing about the gap later; and the search hits the solid at 0
from any gap up to $"tol"\/4$, whatever the velocity. Swept again after a hit, a turning solid would be hit at 0 in
every sweep, and the fifth hit of the step would end in "too many hits". The carry in the solid's axes replaces that
argument: a hit on a turning solid ends the sweeps of the step, so the solid is never swept again from the moment it was
hit, and a hit at 0 just after a response, on a turning solid within $"tol" + "tol"\/16$, is the moment of that
response, which read the solid with the same distance at the same point and pose: no second response, one hit. In the
solid's own axes the solid stands still and its distance is convex, and the carry moves the particle on a straight line
there that does not approach along the normal the response read, so the distance stays at least its value at the hit for
the whole time left, exactly: no rate, no allowance and no curvature bound enter. What is not exact is rounding: the
turns into and out of those axes, below $"tol"\/64$, and the normal written in them, a few rounding units on a face;
beside a cylinder's rim the normal is read from a vector about $"tol"$ long, so it turns by the own point's rounding
over $"tol"$, about $10^(-7)$ rad at $"tol" = 2^(-30)$ m and coordinates near 1 m. Measured on 12,000 generated moves
next to turning boxes, flat solids, plates, cylinders and a paddle, the carry ended no nearer than $0.999998 "tol"$
before the settle (measured, not proved).

A worked example, from the tests: a box of half size 0.5 m at the origin turns at (0, 0, 1) rad/s, and a
particle rests at $0.6 (cos 0.3, sin 0.3, 0)$ m, at $d = 0.073$ m from face `kHighX`. In the box's axes the particle
goes round at radius 0.6 m, so the bound is 0.6 m/s and $K = 1 times (0 + 1 times 0.6) = 0.6 "m/s"^2$, and the face
reaches it when $0.6 cos(t - 0.3) = 0.5 + "tol"$, at $t = 0.3 + arccos((0.5 + "tol")\/0.6) approx 0.8857$ s. With
$"tol" = 2^(-30)$ m, the search takes 3 advances and stops at 0.88568554050660 s, $1.4 times 10^(-10)$ s before that
time, within the test's $2^(-30)$ (this paper's count, from the code's run). The first-order advance alone takes 30.

The solids that do not turn are searched first, then the turning solids, each only up to the earliest hit found so far:
a later hit could not win, and a turning search that reaches that time is free, since the path stayed at $d >= "tol"$ up
to it. So a close call beyond an earlier hit is never reached. Of two turning solids that fill the same space through
the step (same shape, size, pose and motion, bit for bit), only the first in array order is searched: the second, capped
at the first one's hit, would sample other times and stop elsewhere within the hit gap, so a copy would change the hit.
When several solids are hit, the earliest time wins, and equal times keep the lower solid index.

#procedure(
  [`FindFirstHit`, the first hit of a straight path],
  <proc-find-first-hit>,
  inputs: [The start $bold(x)_0$, `velocity_for_this_step` $bold(v)$, `start_elapsed` $t_0$ and `duration`, all
    finite; the solids, the contact tolerance ($>= 0$; 0 gives the plain surface) and the particle's plate side.
    The inputs are not checked here.],
  outputs: [`FirstHit`: the time since $t_0$, the index of the solid hit (`kNoSolid` when the path is free), and the
    distance, normal and face at the hit.],
  fails: [a search toward a turning solid needs more than 128 advances: "too close to call, hover near a
    turning solid".],
  ([Solid that does not turn], [First, for each solid in array order that does not turn (a box with angular velocity
    exactly zero, a flat solid or plate whose angular velocity has no part across its normal longer than $2^(-46)
    |bold(omega)|$, so one that at most spins about its normal, any sphere, a cylinder whose axis does not tilt),
    sampled at $t_0$: if the start's gap is in $[-"tol", 0]$ for the surface that gives $d$, the solid is hit at 0 when
    $"rate" times "duration" < -"tol"$ and not hit otherwise; if the gap is below $-"tol"$, it is hit at 0. Otherwise
    use the closed form of its shape: one face plane for a flat solid, a committed plate or each closed domain side;
    entry and exit times over the faces for a plate or a box; @proc-sphere-first-hit for a sphere;
    @proc-cylinder-first-hit for a cylinder. Keep the time if it is at most `duration`, with the face at the hit.]),
  ([Turning solid], [Then for each solid in array order that turns, but one that fills the same space as an earlier one,
    with `duration` capped at the earliest hit so far: from $t = 0$, repeat $t <- t + "advance"$ with $g$ measured at
    the pose of $t_0 + t$, the advance the larger of $g(t)\/"bound"$ and the positive root of $g + dot(g) s - K s^2\/2$
    (@eq:second-order-advance) when the distance is convex (every turning shape here), $g(t)\/"bound"$ otherwise. Stop
    with a hit at $t$ when $g(t) <= "tol"\/4$, with no hit when $t >= "duration"$, and fail after 128 advances. There is
    no touching rule here: a particle resting on the solid is hit at 0.]),
  ([Keep the earliest], [Return the hit with the smallest time; equal times keep the lower solid index, whatever the
    order of the search. With no hit, return `kNoSolid`.]),
)

== Round solids: sphere and cylinder <sec-round-solids>

A sphere and a finite cylinder are round, so the distance to them is not a face plane's and does not change linearly
along a path. Contact gives them their true distance to the surface, a closed form for the first hit of a path, and
three rules of their own: a rim search, a touching rule on a curved surface and a spin rule (@fig-round-solids).

=== Distance and normal

A sphere with centre $bold(c)$ and radius `radius` is at distance

$ d = |bold(x) - bold(c)| - "radius", quad bold(n) = (bold(x) - bold(c)) / (|bold(x) - bold(c)|) $ <eq:sphere-distance>

from a world point $bold(x)$, with the normal pointing from the centre to the point and face `kCurved`. At the
centre every direction gives the same distance; the code then takes the solid's own −x axis, the normal of `kLowX`,
the first face in face order: the same rule a box follows when faces tie. It is tested by exact equality,
$bold(p) dot bold(p) = 0$ as computed, so the CPU and the GPU take the same branch.

A cylinder is handled in its own axes. With $rho = sqrt(p_x^2 + p_y^2)$, $d_"wall"$ the signed distance to the
wall's surface (unbounded in height) and $d_"cap"$ the signed distance to the nearer cap's plane,

$
  d_"wall" = rho - "radius", quad d_"cap" = |p_z| - "half_height", \
  d = sqrt(max(d_"wall", 0)^2 + max(d_"cap", 0)^2) \
    + min(max(d_"wall", d_"cap"), 0).
$ <eq:cylinder-distance>

The formula is written once for every region, so the CPU and the GPU compute it the same way; three branches only
choose the normal and the face. Write $bold(e)_rho = (p_x, p_y, 0)\/rho$, pointing away from the axis, and
$sigma_z = +1$ when $p_z >= 0$, else $-1$. In this order:

- *Rim*, when $d_"wall" > 0$ and $d_"cap" > 0$: the point is outside the wall and beyond a cap at once, $d =
  sqrt(d_"wall"^2 + d_"cap"^2)$ is its distance to the rim circle, the normal is $(d_"wall" bold(e)_rho + d_"cap"
  sigma_z bold(e)_z)\/d$, and the face is `kHighRim` when $sigma_z = +1$, else `kLowRim`.
- *Wall*, when $d_"wall" >= d_"cap"$: $d = d_"wall"$, normal $bold(e)_rho$, face `kCurved`.
- *Cap*, otherwise: $d = d_"cap"$, normal $sigma_z bold(e)_z$, face `kHighZ` or `kLowZ`.

Inside ($d_"wall", d_"cap" <= 0$) the nearer of wall and cap wins, and a tie goes to the wall. On a region boundary
both branches give the same $d$. On the axis, where $rho = 0$ as computed, $bold(e)_rho$ has no direction; in the
wall branch the code takes the own −x axis as for the sphere. The wall branch is reached on the axis only when
$|p_z| <= "half_height" - "radius"$, so only inside a cylinder at least as long as it is wide. For a cylinder of
radius 0.5 m and half height 0.25 m, the point (0.8, 0, 0.65) gives $d_"wall" = 0.3$ and $d_"cap" = 0.4$, so it
faces the rim at $d = 0.5$ with normal (0.6, 0, 0.8), face `kHighRim`; the point (0.1, 0, 0.2) gives $d_"wall" =
-0.4$ and $d_"cap" = -0.05$, so it is inside at $d = -0.05$ under the top cap, normal (0, 0, 1), face `kHighZ`.
These numbers are this paper's own.

#figure(
  round-solids-figure(),
  placement: auto,
  caption: [The sphere and a cut of the cylinder through its axis. The distance is the true distance to the
    surface; outside the cylinder it comes from the wall, a cap or a rim, by region. Where every direction is
    nearest, the sphere's centre and a point on the cylinder's axis, the normal is the solid's own −x axis.],
) <fig-round-solids>

=== First hit of a path <sec-round-first-hit>

The path meets the solid grown by $"tol"$. Here $bold(q)$ is the start relative to the solid's origin at time $t_0$
and $bold(w) = bold(v) - bold(v)_"lin"$ the velocity relative to the solid, both turned into the solid's own axes.

*Sphere.* The grown sphere has radius $R = "radius" + "tol"$, and the path meets it where $|bold(q) + bold(w) t| =
R$. With $alpha = bold(w) dot bold(w)$, $beta = bold(q) dot bold(w)$ and the gap at the start $g_0 = |bold(q)| -
"radius" - "tol"$,

$
  gamma = g_0 (|bold(q)| + R), quad t_"hit" = gamma / (-beta + sqrt(beta^2 - alpha gamma)).
$ <eq:sphere-hit-time>

$gamma$ equals $bold(q) dot bold(q) - R^2$, but computed from the gap its sign is exactly the sign of the gap that
the touching rule below reads, so the two can never disagree about a start on the grown sphere. The discriminant
$beta^2 - alpha gamma$ is computed in one of two forms, equal in exact arithmetic by Lagrange's identity $|bold(q)|^2
|bold(w)|^2 - (bold(q) dot bold(w))^2 = |bold(q) times bold(w)|^2$:

$
  Delta = beta^2 - alpha gamma quad "when" gamma <= R^2, \
  Delta = alpha R^2 - |bold(q) times bold(w)|^2 quad "otherwise".
$ <eq:sphere-discriminant>

There is no hit when $alpha = 0$, when the path does not approach the centre ($beta >= 0$), or when the root does not
exist ($Delta < 0$); otherwise the hit is kept when $t_"hit" <= "duration"$, with $beta^2 - alpha gamma$ in
@eq:sphere-hit-time read as $Delta$. The root equals the textbook $(-beta - sqrt(Delta))\/alpha$, but it never divides
by a small $alpha$, and on a start near the grown sphere, $gamma$ small, it does not subtract two nearly equal numbers.
For a fixed sphere of radius 0.5 m at the origin and a particle from (−2, 0.3, 0) at (2, 0, 0) m/s (this paper's
numbers): $alpha = 4$, $beta = -4$, $gamma = 4.09 - R^2$, and $t_"hit" = 1 - sqrt(R^2 - 0.09)\/2$, which is $0.8 - 0.625
"tol"$ s. The hit point is (−0.4, 0.3, 0) less $1.25 "tol"$ along x, with normal (−0.8, 0.6, 0).

The discriminant needs the second form. Far from a small sphere, $beta^2$ and $alpha gamma$ are both about $|bold(q)|^2
|bold(w)|^2$ and each rounds by about $epsilon |bold(q)|^2 |bold(w)|^2$, while their difference, $|bold(w)|^2 (R^2 -
h^2)$ with $h$ the distance of the line from the centre, is at most $R^2 |bold(w)|^2$: the hit moved by about $epsilon
|bold(q)|^2 \/ R$. At the edge of the scale the tolerance protects, $|bold(q)| = 2^41.5 "tol"$ and a radius of 1000 tol,
the first form alone would stop a path through the centre 32,150 tol short of the sphere, let a path 1300 tol deep pass
through it with no hit, and hit a path 250 tol beside it (measured). In $alpha R^2 - |bold(q) times bold(w)|^2$ no term
is of size $|bold(q)|^2$: the cross product has length $h |bold(w)|$ and rounds by about $epsilon |bold(q)| |bold(w)|$
per axis, so $Delta$ rounds by about $5 epsilon alpha R |bold(q)|$. Near the sphere, $gamma <= R^2$, both forms have
terms of size $alpha R^2$, and $beta^2 - alpha gamma$ keeps the gap's digits for a start just outside the surface moving
nearly along it, where both its terms are small. For the computed coefficients, $alpha t^2 + 2 beta t + gamma$ at the
computed root is exactly $gamma (Delta' - Delta) \/ (-beta + sqrt(Delta'))^2$, at most $|Delta' - Delta| \/ alpha$, so
the discriminant's rounding moves the hit by at most about $3 epsilon |bold(q)|$ along the distance. Counted to first
order, with the rounding of the gap, of the other coefficients, of the own path and of the solid's pose at $t_0$ (about
$epsilon L$), the hit's true distance is within $14 epsilon |bold(q)| + 3 epsilon L$ of $"tol"$, and a path called free
comes no nearer than $"tol" - 7 epsilon |bold(q)| - epsilon L$. For a cylinder, whose turn into own axes rounds the
start and the velocity by about $2.6 epsilon$ each, read $|bold(q)|$ as the largest own coordinate along the path, not
$rho_0$. These are estimates summed term by term, not a proof. When every coordinate is within $2^40 "tol"$ of the
origin, as `MoveParticle` requires, $|bold(q)| <= 2 sqrt(3) times 2^40 "tol"$ and the total is about 0.013 tol, under
$"tol"\/64$. Measured against an independent double-double reference with radii up to the largest that premise admits,
about $2^39$ tol: at most 0.0024 tol over 8.7 million sphere and cylinder paths, and $3.1 epsilon |bold(q)|$ on fixed
spheres.

*Cylinder.* The cylinder is grown with sharp edges: radius $R = "radius" + "tol"$, half height $H =
"half_height" + "tol"$. The grown cylinder is the part shared by the grown wall, taken as unbounded along the axis,
and the space between the planes of the grown caps, so the path is inside it exactly while it is inside both. Each
of the two is entered and left at most once along a straight path, as a box's face plane is:

$
  "wall:" & quad [t_"wall", t'_"wall"] = \
    & quad quad [gamma_rho / (-beta_rho + sqrt(beta_rho^2 - alpha_rho gamma_rho)), \
    & quad quad quad (-beta_rho + sqrt(beta_rho^2 - alpha_rho gamma_rho)) / alpha_rho], \
  "caps:" & quad [t_"cap", t'_"cap"] = [(d_"cap" - "tol") / (-sigma_0 w_z), (|q_z| + H) / (-sigma_0 w_z)], \
  "hit:" & quad t_"hit" = max(t_"wall", t_"cap") \
    & quad "when" t_"hit" <= t'_"wall", t_"hit" <= t'_"cap" "and" t_"hit" <= "duration".
$ <eq:cylinder-hit-time>

The wall interval comes from the sphere's quadratic in the x and y parts only: $alpha_rho = w_x^2 + w_y^2$,
$beta_rho = q_x w_x + q_y w_y$ and $gamma_rho = (d_"wall" - "tol") (rho_0 + R)$, from the gap, with $rho_0 =
sqrt(q_x^2 + q_y^2)$ and $d_"wall" = rho_0 - "radius"$ as @eq:cylinder-distance computes it. When the start is beyond
the grown wall, $d_"wall" - "tol" > 0$, the interval is the one written above, its discriminant computed as
@eq:sphere-discriminant in the plane across the axis (the cross product's part along the axis, $q_x w_y - q_y w_x$), and
it is empty when the path does not move toward the axis ($alpha_rho = 0$ or $beta_rho >= 0$) or the root does not exist
(a discriminant below 0). Otherwise the path is inside the grown wall from $t = 0$ until the larger root, written
$-gamma_rho \/ (beta_rho + sqrt(beta_rho^2 - alpha_rho gamma_rho))$ when $beta_rho > 0$ so that nothing cancels, or for
ever when $alpha_rho = 0$. The caps' interval is the one written above when the start is beyond a grown cap, $d_"cap" -
"tol" > 0$ with $sigma_0$ the sign of $q_z$, and empty unless the path moves toward that cap ($sigma_0 w_z < 0$);
otherwise the path is between the grown caps from $t = 0$ until it reaches the grown cap it moves toward, or for ever
when $w_z = 0$. A start the distance puts beyond the grown wall or a cap is beyond it here, bit for bit, since both read
the same computed gaps. The hit is the later entry, provided it comes no later than either exit: the same test of entry
and exit as for a box. Both limits count, so a path that meets the sharp rim edge exactly is a hit. A path that goes
into the cylinder through the rim edge leaves both regions long after it enters them, so the rounding of the two entry
times can change which one is later but cannot make the path miss; only a path that grazes the edge sits on the limit,
where a hit and a miss are both safe. (Accepting each entry only where the path is inside the other region at that time
is the same in exact arithmetic, but there a path through the edge can have both entries rejected by rounding and pass
through the solid.) The face, normal and distance reported are those of @eq:cylinder-distance at the hit position.

On the wall or a cap proper that entry is the hit: there the sharp grown surface is the true one. Beside a rim, where
both $d_"wall"$ and $d_"cap"$ are positive at the entry, the sharp corner lies up to $sqrt(2) "tol"$ from the rim, so
the entry is where the *rim search* starts. Along the path the gap $g(t) = d(bold(q) + bold(w) t) - "tol"$, with $d$ the
true distance of @eq:cylinder-distance, is a convex function of time, since the distance to a convex solid is convex
along a line. At a sample $t$ the search reads $g$ and $dot(g) = bold(n) dot bold(w)$, $bold(n)$ the normal there, and
in this order: $g <= 0$ is a hit at $t$; $dot(g) >= 0$ is free, the gap never closes again; when $t + g\/(-dot(g))$ is
later than `duration` it is free, since the gap closing at its present rate, which only slows, does not reach 0 in the
sweep; $g <= "tol"\/1024$ is a hit at $t$; after 16 advances it is a hit where it stands, the safe side; otherwise $t$
advances by $g\/(-dot(g))$. Convexity gives $g(s) >= g + dot(g) (s - t) > 0$ for every $s$ before $t + g\/(-dot(g))$, so
no advance passes a hit, and a path that the sharp shape never contains is free, since the sharp shape contains the true
grown one. The advance is the second-order advance of a solid that does not turn, with a gap curvature bound of 0
(@sec-first-hit), written as the quotient: the square of a gap rate below $1.6 times 10^(-162)$ m/s would underflow to
an advance of 0. A rim hit is at $"tol" <= d <= "tol" + "tol"\/1024$ up to rounding; a path that passes the rim within
$"tol"\/1024$ of the rest gap is hit and loses at most $sqrt(2 times 2^(-10)) = 0.044$ of its speed. On a graze the gap
falls about fourfold per advance, so a path is decided within about 5 advances (2.0 on average over the model's paths).
No hit is ever rejected by a second test: the intervals decide that a path misses the sharp shape, and after the entry
the path is hit there or searched on, each advance proved free. `MoveParticle` uses the hit where the search stopped, as
every hit: nothing moves it. For a fixed cylinder of radius 0.5 m and half height 1 m and a particle from $(0.5 +
"tol"\/2, 0, 3)$ at (0, 0, −1) m/s (the tests' numbers), the path is inside the grown wall all along ($alpha_rho = 0$)
and enters between the grown caps at $2 - "tol"$ s, at $(0.5 + "tol"\/2, 0, 1 + "tol")$, where $d_"wall" = "tol"\/2$ and
$d_"cap" = "tol"$: beside the high rim, $sqrt(1.25) "tol"$ from it. Two advances bring the path to $(0.5 + "tol"\/2, 0,
1 + sqrt(0.75) "tol")$ at $2 - sqrt(0.75) "tol"$ s, $d = "tol"$ within $4.5 times 10^(-7) "tol"$, face `kHighRim`,
normal $(1\/2, 0, sqrt(3)\/2)$; the response leaves $(sqrt(3)\/4, 0, -1\/4)$ m/s.

The other examples of a cylinder of radius 0.5 m and half height 0.25 m at the origin (this paper's numbers): from
(0.2, 0, 1) at (0, 0, −2) m/s the top cap is hit at $(1 - 0.25 - "tol")\/2 = 0.375 - "tol"\/2$ s, at $(0.2, 0,
0.25 + "tol")$; from (−1.5, 0.3, 0) at (2, 0, 0.2) m/s the wall is hit at $0.55 - 0.625 "tol"$ s near (−0.4, 0.3,
0.11), with normal (−0.8, 0.6, 0). From the same start at (2, 0, 0.5) m/s the cylinder is not hit: the path leaves
the space between the grown caps at $0.5 + 2 "tol"$ s, before it enters the grown wall at about 0.55 s, when it is at
height 0.275 m. Seen as geometry, the path crosses the cap's height 0.25 m at $rho = 0.58$ m, outside the disc: it
passes over the rim.

#figure(
  round-first-hit-figure(),
  placement: auto,
  caption: [Paths against the grown shapes, the tolerance exaggerated. The sphere grows into a larger sphere; the
    cylinder grows with sharp edges. A path entering the sharp corner beside the rim is farther than $"tol"$ from
    it there; the rim search advances along the path, two advances here, to the red arc, where $d = "tol"$. The red
    arrow at the sphere's hit is the normal there.],
) <fig-round-first-hit>

=== Starts on or near a round solid <sec-round-starts>

The start's gap $g_0 = d - "tol"$ uses the true distance. A start deeper than $"tol"$ inside the grown solid, $g_0
< -"tol"$, is hit at $t = 0$, as for a flat face. With $g_0$ in $[-"tol", 0]$ the touching rule applies, with $"rate" =
bold(n) dot (bold(v) - bold(u))$, $bold(n)$ the normal at the start in world axes and $bold(u)$ the surface's velocity
there, the very numbers a response reads (a spin about the centre or the axis adds nothing along $bold(n)$ but rounding;
a cylinder's tilt within the bound below adds its true surface speed): the solid is not hit during this sweep when
$"rate" times "duration" >= -"tol"$, and it is hit at $t = 0$ otherwise. It is safe because the true signed distance to
a convex solid is a convex function of position, so along the straight path $d(t) >= d(0) + "rate" times t >= d(0) -
"tol"$. `MoveParticle` starts every sweep at $d = "tol"$ (a hit or the start move put it there, a rim hit within
$"tol"\/1024$ of it), so $d(t) >= "tol" - "tol" = 0$; the part of the window below 0 only absorbs rounding, and the
settle at the end of `MoveParticle` puts the particle back at $"tol"$. It is the same tolerance as for a flat face,
with no term for the curvature. A cylinder start outside the touching window and beside a rim is read against its
bounding surfaces first (@sec-first-hit): resting on the wall's unbounded surface or on the cap's plane, it is free.
Otherwise a start inside the grown sharp cylinder with a positive gap $g_0$ lies in a rim corner, both distances in
$(0, "tol"]$; its entry is 0, and the rim search decides. For a sphere of radius 0.5 m at the origin, a particle at
$(-(0.5 + "tol"), 0, 0)$ moving at (0, 1, 0) m/s, along the tangent, is free; moving at (1, 0, 0) m/s it is hit at 0
(the tests' numbers).

#procedure(
  [The first hit of a straight path on a sphere],
  <proc-sphere-first-hit>,
  inputs: [The start and the velocity, in world axes for the touching rule, and relative to the sphere in its own
    axes for the root; `radius`, the contact tolerance and `duration`.],
  outputs: [The hit time since the start of the sweep, or no hit. The normal and face come from
    @eq:sphere-distance at the hit position.],
  fails: [never.],
  ([Read the start], [Compute the distance and the normal in world axes and the gap $g_0$. Below $-"tol"$: hit at 0.
    In $[-"tol", 0]$: the touching rule with the rate from the surface's velocity, hit at 0 when $"rate" times
    "duration" < -"tol"$, no hit otherwise.]),
  ([Find the root], [Compute the three coefficients of @eq:sphere-hit-time, the constant from the gap, and the
    discriminant by @eq:sphere-discriminant. No hit when the velocity is zero, the path does not approach the centre
    or the root does not exist.]),
  ([Keep the hit], [Compute the root without cancellation; it is the hit when it is at most `duration`.]),
)

#procedure(
  [The first hit of a straight path on a cylinder],
  <proc-cylinder-first-hit>,
  inputs: [The start and the velocity relative to the cylinder, in its own axes; `radius`, `half_height`, the
    contact tolerance and `duration`.],
  outputs: [The hit time since the start of the sweep, or no hit. The normal and face come from
    @eq:cylinder-distance at the hit position, a rim included.],
  fails: [never.],
  ([Read the start], [Compute the true distance at the start, in world axes, and its gap $g_0$.]),
  ([Bounding surfaces, then the touching rule], [For a start beside a rim, read the wall, unbounded along the axis,
    and the cap's plane on the start's side: no hit when the start rests on either, a gap in $[-"tol"\/8,
    "tol"\/16]$ sinking at most $"tol"\/64$ during the sweep, whatever the distance's gap. Then $g_0$ below $-"tol"$:
    hit at 0; in $[-"tol", 0]$: the touching rule.]),
  ([Find the entry], [Compute the times the path is inside the grown wall, unbounded along the axis, with
    @eq:cylinder-hit-time, the constant from the gap: from the first root to the second when the start is beyond the
    grown wall ($d_"wall" - "tol" > 0$), empty when it does not approach the axis or the root does not exist; from 0
    to the larger root, or for ever, otherwise. Compute the times it is between the grown caps' planes: from
    $(d_"cap" - "tol") \/ (-sigma_0 w_z)$ to the far grown cap when the start is beyond a grown cap, empty when it
    does not move toward that cap; from 0 to the grown cap it moves toward, or for ever, otherwise. The entry is the
    later of the two entries, when neither interval is empty and it comes no later than either exit and no later than
    `duration`; no hit otherwise. A start in a rim corner has the entry 0.]),
  ([Keep the hit], [An entry on the wall or a cap proper, as @eq:cylinder-distance reads the point there, is the
    hit. Beside a rim, the rim search from the entry: advances of $g\/(-dot(g))$ on the true distance until $g <=
    "tol"\/1024$ (a hit), $dot(g) >= 0$ or the end of the sweep (no hit), at most 16.]),
)

=== Slide and spin <sec-slide-and-spin>

After a hit the response leaves a velocity along the tangent plane at the hit. The sweep goes on along that tangent
in a straight line. On a sphere or a cylinder wall the path leaves the surface, its distance growing as
$("speed" times "time")^2\/(2 "radius")$; on a cap it stays on the plane, as on a flat face. By the convexity above,
a straight path from the surface cannot enter the same solid again in this step, so a round solid is hit at most
once per sweep, and sliding round a sphere does not run into the limit of four hits. Gravity or the pressure brings
the particle back to the surface in later steps, and over many steps it follows the curve; a particle sliding from
the top of a frictionless sphere leaves it where $cos theta = 2\/3$, $theta$ measured from the top.

A turn about a sphere's centre, or about a cylinder's own axis, moves the surface but not the shape; so does a turn of a
flat solid or a plate about its normal, since both are unbounded sideways (@sec-first-hit). Such a solid is swept and
slid as one that does not turn, with the closed forms above, and the spin enters only through the solid velocity
$bold(u)$, which always uses the full angular velocity: in the response, and in the rate the touching rule reads, so the
two agree bit for bit (@sec-first-hit). The turn that changes the shape is none for a sphere, and for a cylinder the
part of $bold(omega)$ across its axis, $bold(omega)_"across" = bold(omega) - (bold(omega) dot bold(e)_z) bold(e)_z$,
with $bold(e)_z$ the cylinder's own z axis (its `axis`) at the start of the sweep. A cylinder is a turning solid only
when $|bold(omega)_"across"| T |"half_size"| > "tol"\/8$, when its shape moves by more than $"tol"\/8$ during the step;
it then uses the stepping search of @sec-first-hit and the carry in its own axes of @sec-contact-response, and the
quarter-turn limit applies to $|bold(omega)_"across"| T$. A spin given along the axis stays below that bound up to
rounding. Below the bound the closed form keeps the axis of the sweep's start, while $bold(u)$ keeps the tilt, and the
touching rule reads the surface's normal speed where the sweep starts. A particle that slides across the tilting surface
keeps that speed while the surface under its new position moves the other way, so the gap falls by up to $2
|bold(omega)_"across"| max|bold(r)| T < "tol"\/4$, since $max|bold(r)| <= |"half_size"|$; a sweep the closed form
decides keeps the $"tol"\/8$. So the true grown shape is entered by up to $"tol"\/4$ without a hit, outside the
$"tol"\/16$ of @sec-first-hit; no hit into the solid is missed, the particle ends at least $"tol" - "tol"\/16 -
"tol"\/4 = 0.6875 "tol"$ from it, above the end check's $"tol"\/2$, and the settle lifts it back (measured: 0.759 tol
before the settle, for a cylinder of radius 0.1 m and half height 2 m at 0.99 of the bound, the tests' numbers).
Measured from $bold(v)_"lin"$ alone, a cap sinking at $3 times 10^(-10)$ m/s under a particle it had just stopped looked
approached, beyond any rounding bound, and was hit again at 0 until "too many hits", at every step length. Why not treat
a spinning roller as turning: the carry on a turning solid moves the particle in the solid's axes, so it would drag a
particle round the roller even with friction 0. Through the solid velocity, the spin acts by friction only. For a
cylinder of radius 0.5 m at the origin spinning at (0, 0, 10) rad/s, a particle hitting the wall at (−0.5, 0, 0) with
velocity (1, 0, 0) m/s meets a surface moving at (0, −5, 0) m/s: the approach speed is −1 m/s, and the particle keeps
(0, 0, 0) m/s with friction 0 and takes (0, −0.5, 0) m/s with friction 0.5 (this paper's numbers, by
@eq:contact-response).

== Response and slide <sec-contact-response>

=== The response at one surface

`ComputeContactResponse` changes one velocity $bold(v)$ at a surface with normal $bold(n)$ and solid velocity
$bold(u)$. A solid blocks motion into it and rubs against motion along it (papers call this Coulomb friction). The
particle's speed toward the surface, measured from the moving solid, is the approach speed

$ a = bold(n) dot (bold(v) - bold(u)), $

negative when the particle approaches. Then

#[
  // The longest line of this equation, with its number, is a few points wider than the text area at the body size.
  #set text(size: 10pt)
  $
    bold(v)' = bold(v) - a bold(n), quad s_"side" = |bold(v)' - bold(u)|, \
    bold(v)'' = cases(
      bold(v) & "if" a >= 0,
      bold(v)' & "if" a < 0 "and" mu = 0,
      bold(u) & "if" a < 0 "and" mu >= s_"side"\/(-a),
      bold(v)' + (mu (-a)) / s_"side" (bold(u) - bold(v)') & "otherwise",
    )
  $ <eq:contact-response>
]

A velocity that leaves or slides along the surface comes back unchanged, and a velocity with no sideways speed left
sticks. The friction $mu$ is the particle's `friction` times the solid's `friction_scale`. In words: the speed into the
solid is removed; then friction takes $mu$ times that speed off the sideways speed $s_"side"$, measured from the solid.
When that would take all of it or more, the particle sticks and takes the solid's velocity; otherwise it slips with less
sideways speed. This is the friction response of the snow paper by Stomakhin et al. [19], with the sideways speed
measured from the solid. The removal is done once, the approach recomputed from the new velocity, and the rest removed
again. The result is exact only up to rounding: its approach, computed again, is zero within a few rounding units of the
speeds involved and can be slightly negative. With machine epsilon $epsilon = 2^(-52)$, each operation rounds by at
most $epsilon\/2$ of its result, and a dot product with the unit normal by at most $2 epsilon$ times the length of
its other vector. Let $S = |bold(v)| + |bold(u)|$. After the first removal, $bold(v)' - bold(u)$ is the sideways part
of $bold(v) - bold(u)$, so $|bold(v)' - bold(u)| <= S$ and $|bold(v)'| <= 2 S$. The second removal recomputes the
approach to within $2 epsilon S$ and its subtraction moves the approach by at most $epsilon\/2 dot 2 S = epsilon S$,
so at most $3 epsilon S$ stays. A slip keeps $1 - mu (-a)\/s_"side" <= 1$ times that and rounds its blend by at most
$2 epsilon S$ more; a stick returns $bold(u)$, whose approach computes to exactly 0. Computing the approach of the
result adds at most $2 epsilon S$: in all at most $7 epsilon S$. The code bounds it by $2^(-46) A = 64 epsilon A$
(`ComputeLargestApproachLeftAfterResponse`), with $A$ the sum of the absolute axes of $bold(v)$ and $bold(u)$. $A >=
S$, and unlike a length it squares nothing, so the bound stays right for speeds whose squares underflow; it holds for
$A$ between $2^(-1000)$ and $2^500$ m/s. A later test of whether such a velocity still approaches compares with that
bound, not with 0. For a fixed flat solid with normal (0.6, 0, 0.8), a velocity (−2, 0, −2) m/s with friction 0 keeps
an approach of $-2^(-55)$ m/s, within the bound of $2^(-44) = 5.7 times 10^(-14)$ m/s; the same velocity times
$2^(-830)$ keeps $-2^(-885)$ m/s, within $2^(-874)$ m/s, where a bound built from lengths would be 0.

For a fixed flat solid with normal (0, 0, 1) and an incoming velocity of (3, 0, −1) m/s (@fig-contact-response, the
tests' numbers): $a = -1$ m/s, so $bold(v)' = (3, 0, 0)$ and the sideways speed is 3 m/s. With $mu = 0.5$,
friction takes 0.5 m/s and the particle slips on at (2.5, 0, 0) m/s. With $mu = 3$ or more, friction would take
all 3 m/s: the particle sticks at (0, 0, 0). A head-on velocity (0, 0, −2) m/s at a solid moving at (0, 0, 0.5)
m/s becomes (0, 0, 0.5) m/s.

#figure(
  contact-response-figure(),
  placement: auto,
  caption: [One velocity at a fixed flat solid: the approach part is removed, and friction takes friction × 1 m/s
    off the 3 m/s sideways part. With friction 0.5 the particle slips; with friction 3 nothing is left and it
    sticks.],
) <fig-contact-response>

Two choices in @eq:contact-response matter for the code. First, the approach is removed in world coordinates, as
$bold(v) - a bold(n)$, not from the velocity measured from the solid, $bold(v) - bold(u)$, with $bold(u)$ added back
afterwards. That round trip would erase a small sideways velocity next to a fast solid. With friction 0 at a flat solid
with normal (0, 0, 1) sliding sideways at $10^8$ m/s, a particle at $(10^(-9), 0, -1)$ m/s keeps its x part of $10^(-9)$
m/s in world coordinates, while the round trip computes $(10^(-9) - 10^8) + 10^8 = 0$, since doubles near $10^8$ are
$1.5 times 10^(-8)$ apart (this paper's example). Second, the stick test compares $mu$ with the quotient, $mu >=
s_"side"\/(-a)$, not the product with the sideways speed, $mu (-a) >= s_"side"$. The two forms round differently at the
limit: with sideways speed 3 m/s and approach −0.7 m/s, the friction $3\/0.7$ rounded to a double sticks by the
quotient, while the product rounds to $2.9999999999999996 < 3$ and would slip at $4.4 times 10^(-16)$ m/s. Overflow is
no reason for either form: an infinite product still compares correctly.

Each of the particle's two velocities gets the response with its own approach speed. A particle whose
`for_this_step` is (0, 0, −1) m/s and whose `for_next_step` is (1, 0, −3) m/s meets a fixed flat solid with
friction 0.5: `for_next_step` has approach −3 m/s and sideways speed 1 m/s, and $0.5 >= 1\/3$, so it sticks at
zero; `for_this_step` has approach −1 m/s and no sideways speed, so it too becomes zero. The record keeps both
approach speeds, −3 and −1 m/s.

=== Moving one particle <sec-move-particle>

`MoveParticle` moves one particle for one step in five steps (@proc-move-particle): check the inputs, classify the
start, find the first hit, apply the joint response, and settle and check the end. Without any hit the end position is
$bold(x)_0 + bold(v) T$, one multiplication and one addition per axis, and both velocities come back unchanged.

The start is classified against every solid at the start of the step, in three parts. First the checks that fail,
every solid in array order at the start as given, and the first solid that fails decides. For a committed plate,
being more than $"tol"$ beyond its other face is checked first. Then a start deeper than `start_overlap_tolerance`
inside a solid is an error. The depth is read before any move, so a move cannot carry a start that is too deep out
of the solid and hide it.

Then the start moves once off every surface closer than $"tol"$, of every solid together, before the sweep and
whatever its velocity, to a point at $d >= "tol"$ from each, so a particle placed next to solids, by a source or by
a change of cell size, never fails the end check for that reason. With one near solid the move is along its normal
to $d = "tol"$; in a corner of the domain box each closed side closer than $"tol"$ is a surface of its own, as in the
sweep. With several, one move per solid in turn would not do: in a wedge sharper than a right angle each solid's move
pushes the start toward the other (@fig-move-off-near-surfaces, left), and a start resting on both faces failed at
every step length. The move is the smallest change $bold(w)$ from the start $bold(x)_0$ with $d_i + bold(n)_i dot
bold(w) >= "tol"$ for each near surface $i$, its *shortfall* $"tol" - d_i$ met along its normal. That problem is
convex, so its answer meets at most three surfaces as equalities: the solver tries each surface alone, each pair
and each triple, solves their equations by Cramer's rule, and keeps the shortest change that meets every surface.
Two flat faces meeting at a wedge angle $a$ (180 degrees minus the angle between their normals) give a move of
$"tol" \/ sin(a\/2)$ along the bisector from a start on both: 2 tol at 60 degrees.

A round surface's normal turns as the point moves, so the move is solved again from each iterate, $bold(x)_(k+1) =
bold(x)_0 + bold(w)$ with the distances and normals read at $bold(x)_k$: $d_i (bold(x)_k) + bold(n)_i dot (bold(x)_0
+ bold(w) - bold(x)_k) >= "tol"$. Every shape's distance is convex (@sec-round-solids), so $d_i (bold(y)) >= d_i
(bold(x)) + bold(n)_i (bold(x)) dot (bold(y) - bold(x))$: each iterate the solver finds is at the rest gap of every
surface it read, up to the solver's slack, and since it then meets its own equations, the next one is no farther from
$bold(x)_0$. This holds from the first iterate that was not shortened (below): a deep start can end beyond the rest
point, still at the rest gap of both surfaces. The slack includes the rounding of composing $bold(w)$, which grows with
the multipliers, so no iterate is trusted: the last one is kept only after its true distances are read. Under a ball of
radius $R$ resting on a floor, a *tangent contact*, the free space is a *cusp* whose angle shrinks to 0 at the contact.
The first iterate from deep in the cusp overshoots out along the floor, where the two tangent planes meet; the next ones
come back to the rest point $2 sqrt(R "tol")$ from the contact, both distances exactly $"tol"$
(@fig-move-off-near-surfaces, right): 5 iterates at $R \/ "tol" = 2^29$, within $10^(-4)$ of it after the largest
number, 8, at $R \/ "tol" = 2^40$. The iterates stop when one moves less than $"tol" \/ 64$ and is within $"tol" \/
1024$ of the rest gap of every solid; a surface that an iterate comes within $"tol"$ of joins the next one. The segment
from $bold(x)_0$ to each iterate is swept against every other surface, so a long move cannot pass through a thin solid:
a move that would cross one stops where it first comes within $"tol"$ of it, and that surface joins the next iterate,
linearised there. Surfaces with the same normal share one equation, the most demanding. The particle is displaced
without a matching velocity, so each change is shortened to at most $2^22 "tol" = h \/ 256 + L \/ 2^18$ (a 256th of a
cell plus 4 micrometres in a one-metre scene), which covers the rest point of every tangent contact, $2 sqrt(R "tol") <=
2^21 "tol"$. The last iterate is kept when every solid is at least $"tol" - "tol" \/ 128$ from it by its true distances.
A start with no such point within that length is the scene error "starts in narrow gap": two solids facing each other
less than $2 "tol"$ apart, a start within rounding of the contact point of a ball on a floor, a pocket too small for a
point at $"tol"$ from each side, or a start deep at the apex of a flat wedge sharper than about $2^(-21)$ rad. The grown
solids overlap there, so a sweep stops a moving particle before it, and a shorter step does not help. The same error
names a start near surfaces facing more than four different ways, which one move cannot read at once; surfaces with the
same normal, such as a ground lying on the domain's bottom or floors stacked closer than $"tol"$, share one target, the
most demanding, up to 16 surfaces in all. A known limit stands beside the start near the contact point: a solid within
$"ulp"(R) \/ (2 sqrt("tol" \/ R))$ of a cusp's rest point (0.0014 tol for a ball of 0.5 m, 128 tol for 1 km), where the
ball's rounded distance moves the linearised vertex past the wall, so no subset of the targets has an answer although
the rest point fits. The failure names the near solid latest in array order.

#figure(
  move-off-near-surfaces-figure(),
  placement: top,
  caption: [The start's move off several near surfaces. Left: at the apex of a 60 degree wedge, moving up off the
    floor takes the start into the other face, and moving off that face takes it back to 0.25 tol from the floor
    (faint); one move reaches the point at $"tol"$ from both. Right: the cusp under a ball of radius 12 tol resting
    on the floor, to scale. Each iterate is measured from the start $x_0$; the first overshoots along the floor,
    and the next come back to the rest point.],
) <fig-move-off-near-surfaces>

Then the start has a response when it was inside a solid as given, $d < 0$, or when either velocity approaches an
active surface at the moved start (@sec-contact-response); "approaches" there means an approach speed below 0, or
below $2^(-46) |bold(omega) times bold(r)|_1$, the rounding of a spinning solid's surface velocity: a floor spinning
about its normal at 100 m/s at the particle has no velocity along its normal, but computed it has about $10^(-14)$
m/s, which would be a hit. The response is one joint response over the active surfaces read at the moved start, not
at the start as given: the sweep that follows reads the normals there, and the response must leave no approach along
those. It is one hit, however many surfaces; the kind is "started inside solid" when the start was inside a solid,
else "hit". Otherwise the move is silent: velocities, kind, hit count and record are unchanged, and a touching
particle that leaves is free. A surface near the start as given but farther than $"tol" + "tol"\/16$ after the move
takes no part: of two parallel floors $"tol"\/4$ apart, only the upper one, which the particle rests on, responds and
is charged.

The record is that of the first surface, in array order of the solids and then face order, among the active surfaces
the start was inside or a velocity approaches, with hit fraction 0. A flat solid with surface at $z = 0$ rising at
2 m/s, under a particle at rest at $z = "tol"$ for 0.1 s: the particle approaches the solid at −2 m/s, so it is a hit
at fraction 0, both velocities become (0, 0, 2) m/s, and the particle ends carried at $z = 0.2 + "tol"$. The same
particle at $(0, 0, "tol"\/4)$ moving at (1, 0, 2) m/s, as fast as the floor along its normal (an approach speed of
exactly 0, which is no approach), is moved to $z = "tol"$ silently and ends at $(0.1, 0, 0.2 + "tol")$.

No hit is moved before its response: a rim hit is where the rim search found the true distance within
$"tol"\/1024$ of $"tol"$ (@sec-round-solids).

At each hit, at the start or along the path, both velocities get one *joint response* over the *active surfaces*: every
surface of every solid that the particle is within $"tol" + "tol"\/16$ of, read at its position then (not the normal
recorded at a hit, stale once the particle has slid along a ball; not a surface farther away, such as a ceiling hit 0.1
m above a floor touched earlier; not a solid passed at a bounding surface's level, @sec-first-hit), and the surface hit,
with the hit's own normal. A surface the same bit for bit as one listed, in normal, solid velocity, friction and
`reports_reaction`, is dropped: an exact copy adds nothing, so 17 or 40 coincident floors take one place. The rest are
sorted by value (normal, then solid velocity, then friction, then a reacting solid first, then solid index), so every
sum and every tie below reads them in an order their values decide, and the velocities and the reaction are the same
bits for every order of the solids array. The move off near surfaces at the start and the settle are not sorted: they
read the solids in array order and count an exact copy as a solid of its own, so a reordered array or a copy can change
the position by a unit in the last place (9 and 2 of 26,216 moves near round solids, at most $4.4 times 10^(-16)$ m), a
known limit; sorting their targets would change the rounding of every move whose array order is not the sorted one. A
coincident surface that is not an exact copy (rougher, smoother, or reacting) stays; with a moving solid a smoother one
changes the result by rounding only, at most $2.2 times 10^(-14)$ of the speed (measured). Surfaces whose normals agree
within $2^(-40)$ on every axis share one *direction*, with the normal of the first.

One active surface: each velocity gets the response above, nothing else. Several: for a velocity $bold(v)$, each
direction's target is the largest $-bold(n)_i dot (bold(v) - bold(u)_i)$ of its surfaces, $bold(u)_i$ the solid's
velocity at the particle. When no target is above the velocity's bound so far, $bold(v)$ keeps its bits. Otherwise the
solver of the start's move gives the smallest change $bold(w) = sum_k lambda_k bold(n)_k$ that meets every target,
over all directions (up to eight): the smallest change meets at most three as equalities, so the subsets of at most
three are tried, 92 at most. $lambda_k >= 0$ is the *push* of direction $k$, and $bold(v)_0 = bold(v) + bold(w)$ the
frictionless velocity. Two fixed surfaces keep the part along their common line, so a particle in a V-groove slides
on along it, and one pushed into a cusp or an acute wedge stops; three stop it; moving solids give the velocity that
approaches none, which can be faster than either: a floor rising at $V$ under a fixed face at 60 degrees carries the
particle out along the apex at $(V \/ tan 60 degree, 0, V)$. In a wedge of 120 degrees, friction 0, $(-1, 1, -1)$
gives $(0, 1, 0)$; responses one surface after the other would give $(-0.25, 1, 0.433)$ or $(0.183, 1, 0)$ by which
was listed first.

Each direction acts through its *pushing surface*: among its surfaces whose target is within $2^(-40)$ of the
speeds of the direction's (they push), the one with the largest friction $mu$, then one that reports its reaction,
then the first in sorted order. So a coincident copy as rough or smoother changes nothing, and a rougher one acts:
a ground with twice the friction lying on a floor acts for it. Its *friction limit* is $L_k = mu_k lambda_k$, the
most sideways speed its friction can take in this response. Friction then gives a change $bold(F)$:

- one used direction with friction: the response above with its own normal, solid velocity and friction, so a hit on
  one surface beside others that are not approached is the single-surface response, bit for bit (without friction it
  is $bold(v)_0$, the same up to rounding);
- several, with one solid velocity $bold(u)$ (fixed solids, or the faces of one moving solid): the surfaces act as
  one. With $bold(s) = bold(v)_0 - bold(u)$ and $L = sum_k L_k$, the velocity is $bold(u)$ when $L >= |bold(s)|$
  (stick), else $bold(v)_0 + (L \/ |bold(s)|) (bold(u) - bold(v)_0)$ (slip). This is the exact answer of friction
  with these pushes, and a wedge amplifies friction, as it should: at the rest point of a 30 degree wedge, $(-1, 1,
  -1)$ makes pushes 2.732 and 2, so friction 0.5 stops the particle;
- several, moving differently: the mean, over every order of the used directions (two or six), of their own frictions
  applied one after the other from $bold(v)_0$, each taking $min(L_k, "sideways speed")$ off the sideways velocity
  relative to its own solid at that moment. The mean does not depend on any order; when the solid velocities differ only
  by rounding it agrees with the case above to $1.7 times 10^(-14)$ of the speed. It approximates the exact answer of
  the same friction model: median 0.046, p90 0.19, p99 0.37 and at worst 0.66 of the largest speed over 2,418 draws with
  friction up to 2 and solids up to 1 m/s apart. Adding each surface's own friction from the same $bold(v)_0$ instead
  reverses the sliding when two solid velocities are one rounding unit apart. A known limit of the approximation: each
  step stops at sticking to its own solid at that moment, but a later step of the other surface moves the velocity on
  and the mean keeps both, so a surface's own friction can push the particle past sticking to its solid, reversing the
  sliding relative to it: measured in 1,331 of 24,401 generated responses that used the mean (5.5 %), by up to 0.22 and
  at p99 0.072 of the summed speeds. The exact answer for solids that move differently is left to the owner.

The result is $bold(v)_0 + bold(F)$ when it approaches no active direction beyond its bound. Otherwise, and always when
the solids move differently, a second frictionless change is made from $bold(v) + bold(F)$, not from $bold(v)_0 +
bold(F)$: the pushes are found afresh, so friction lifts a particle off a surface only when it overcomes what pressed it
there. Beside a floor, an upright rising at 2 m/s and a particle pushed into both at 1 m/s each: friction 0.5 leaves (0,
0, 0), friction 1.5 leaves (0, 0, 0.5); from $bold(v)_0 + bold(F)$ friction 0.5 would lift it at 0.5 m/s. Where normals
depend on each other (three faces sharing one line, coincident faces) the smallest change has several sets of pushes,
and the friction, which reads them, would jump with the rounding that picked one (up to 0.70 of the speed for a
$10^(-13)$ change of the velocity). So among the changes no longer than the shortest plus its bound the solver keeps the
one with the largest $sum_k mu_k lambda_k$, the largest value of a linear function over the admissible pushes, which
varies continuously with the velocity. And the solver's "no change" reads the bound so far, not its own: a real approach
of $10^(-13)$ m/s beside a floor sliding at 100 m/s is removed.

The solve rounds: one pair leaves about $2^(-52) \/ (1 + c)$ of its targets, with $c$ the dot of the two normals, and
up to four more solves on the residual bring it within the bound, so a pair is used for a velocity only when $1 + c
>= 2^(-40)$, a wedge of at least $1.35 times 10^(-6)$ rad. Every cusp a particle rests in is wider: at the rest point
its angle is about $2 sqrt("tol" \/ R) >= 2^(-19)$. Below the limit, a *sliver* (a plank lying on a floor with a
rounding-level tilt), or solids closing on the particle, give no change, and the particle sticks to the active
surface it approaches fastest: it takes that solid's velocity, and a surface the new velocity still approaches beyond
the bound is "too close to call, squeezed between solids": a ceiling coming down on a floor. A frictionless velocity
faster than 64 times the largest speed involved (both velocities before the response and the active solids'
velocities) is a squeeze too: a wedge closing at speed $V$ pushes the particle out at $V \/ sin a$, unbounded as it
flattens, so one face closing on a fixed one squeezes below $"asin"(1\/64) = 0.8953$ degrees and two faces closing
symmetrically below $2 "asin"(1\/64) = 1.7906$ degrees, both closed forms, since the cap reads the speeds before any
friction. The geometry and the speeds decide, so at a hit at the start of the step a shorter step does not help,
and the step module decides what a lasting squeeze does; at a later hit a step that ends before it does, until the
solids reach the particle at the start of a later step. A squeeze names the solid the failing velocity approaches
fastest. The response's bound,
$2^(-46) (|bold(v)|_1 + |bold(w)|_1 + sum_i |bold(u)_i|_1)$ for each change made, raises the move's bound of that
velocity; with several active surfaces, a bound whose product with the time left exceeds $"tol" \/ 64$ is a squeeze
too, too fast for the step, which a shorter step cures.

Every change of `velocity.for_next_step` made against a solid with `reports_reaction` is added to the particle's
reaction, with the position of the first such change: with one active surface the whole change; with several, each
used direction's push $lambda_k bold(n)_k$ and its share of $bold(F)$ to its pushing surface's solid (after a second
change, its pushes and the first's friction shares), and a stick's whole change to the solid stuck to. A
frictionless surface pushes only along its normal, so each solid receives its own push. Only `for_next_step` counts,
because it is the velocity the particle keeps; `for_this_step` only moves it during this step. The solids module
turns these changes, times each particle's mass, into the force on the solid. That force then comes from the very
velocity changes that stopped the particles, so the same geometry decides both, as Batty, Bertails and Bridson argue
for coupling liquids and solids [21]. A particle pushes at most one reacting solid per step; a second, different one
is "too close to call, second reacting solid", and within one response the charges go in ascending solid index, so it
names the higher. A particle in the crease of two reacting solids that pushes into both fails at every step length.
A change of exactly zero adds nothing, so it neither fills the record nor conflicts: a solid's count of hits counts
only the particles whose `for_next_step` changed at it.

On a solid that does not turn, the sweep starts again from the hit position with the new `for_this_step` for the time
left. A fifth hit in one step (`kMaxHitsPerStep` is 4) is "too close to call, too many hits", and so is a hit with
more than eight directions or 16 surfaces active; the start alone, one hit, never is. Where the rule is not
continuous: at the edge of the window, a surface $"tol" + "tol"\/16$ away is met together with the others or an
instant later, which no rule removes but which rounding cannot cross, since a particle at rest sits $"tol"\/16$ inside
it. Known limits: a fast particle falling into the neck of two touching balls meets one ball, then the other, as
separate hits, and zig-zags; the step needed shrinks in proportion to $sqrt(R "tol") \/ "speed"$ (a 0.1 s step at
2 m/s needed up to 1/256 of it in the tests); four moving faces within a few $"tol"$ of each other but not at one
rest point are met one after the other, and 13 of 283,929 such corners fail at every step length.

After a hit on a turning solid the particle is carried in the solid's own axes for the rest of the step (the carry), as
the proof of concept did. A sphere, a cylinder that only spins about its own axis, and a flat solid or a plate that only
spins about its normal, are not turning solids here (@sec-round-solids, @sec-first-hit). After the response, the
relative `for_this_step` at the hit, $bold(v) - bold(u)(bold(x))$ with $bold(u)$ the surface velocity at the hit
position and pose, is turned into those axes with the solid's axes at the middle of the time left, $bold(v)_"local" =
A_"mid"^T (bold(v) - bold(u)(bold(x)))$; its part into the face, along the normal of the hit written in own axes, is set
to zero; the particle advances in those axes for the time left $t_"left"$, $bold(p) + bold(v)_"local" t_"left"$, a
straight line there; and it is placed with the solid's pose at the end of the step. Both velocities stay as the response
made them. Why the middle axes: the solid carries the surface's motion at the particle exactly (the own point stays),
and the relative motion runs along a line in world axes while the solid turns under it. Turned with the axes of the hit,
a frictionless particle at rest on a turntable drifted out by $r a^2\/2$ a step, $a = |bold(omega)| t_"left"$ the turn
(6.4 % of $r$ over 50 steps of 0.1 s at 0.5 rad/s); taking the world line for the whole velocity moved that drift to a
stuck particle, and added energy. With the middle axes, the midpoint rule of the turn, a stuck particle keeps its own
point exactly, and a frictionless one at rest on a face turning about its normal ends at radius $r (1 + a^4\/48 +
dots)$, $r a^3\/24$ behind its start: third order a step, though not always negligible, +2 % of $r$ a step at $a = 1$
rad, near the largest turn a step allows. The path's mean velocity agrees with the velocity the response returned to
first order in $a$. Turned with the middle axes, a relative velocity tangent at the hit may point into the face by up to
$sin(a\/2)$ of itself when the face turns toward that line; the clamp keeps that part out. When the face turns away from
the line, that part points out and is kept, a known choice: the particle ends up to $sin(a\/2) |bold(v) - bold(u)|
t_"left"$ off the face, as a free flight in the solid's axes, while the velocity the response returned has no part along
the normal (a top face tilting at 0.5 rad/s under a sliding particle: up to 41,617 $"tol"$ at $T = 1\/120$ s, $5.3 times
10^(-3)$ m at 0.1 s). It does not build up from step to step, since the next sweep and gravity bring the particle back,
and the path converges at first order in the step. A particle that leaves the face is carried too, a known choice:
the stepping search hits it at 0 whatever its velocity, its record has kind "hit" with a positive approach speed, and
the rest of its free flight is a straight line in the solid's axes, bent in world axes (leaving at 3 m/s a face
turning at 2 rad/s, 0.2 m from the axis: +2.6 m/s recorded, and the end $3 times 10^(-6)$ m from the straight flight
after 1 ms). The proof of @sec-first-hit is unchanged: the carry is still a
straight line in own axes with no part along the hit's normal into the solid. The cost is one more pose. The hit loop
ends there; why no later sweep may meet the solid again is in @sec-first-hit. Before that, every other solid $j$ is
tested: the call is "too close to call, turning solid near another solid", naming the turning solid, when

$ d_j - "tol" <= t_"left" (|bold(v)_"local"| + |bold(v)_"lin"| + |bold(omega)| r + |bold(v)_("lin", j)| +
|bold(omega)_j| r_j), $

with $d_j$ the distance to solid $j$ at the hit, $bold(v)_"lin"$, $bold(omega)$ the turning solid's motion,
$bold(v)_("lin", j)$, $bold(omega)_j$ solid $j$'s, and $r$, $r_j$ the distances from the hit position to each solid's
origin. The right side bounds how far the particle and solid $j$ can close in $t_"left"$. The carry puts the particle at
$bold(x)(s) = bold(o) + bold(v)_"lin" s + R(s) A (bold(p) + bold(v)_"local" s)$, $R(s)$ the turn by $bold(omega) s$, so
$bold(x)(s) - bold(x)(0) = bold(v)_"lin" s + (R(s) - I) A bold(p) + R(s) A bold(v)_"local" s$; a turn by an angle $a$
moves a vector by at most $2 sin(a\/2) <= a$ times its length, so the particle moves by at most $s (|bold(v)_"lin"| +
|bold(omega)| r + |bold(v)_"local"|)$. In solid $j$'s axes the same argument adds $s (|bold(v)_("lin", j)| +
|bold(omega)_j| r_j)$, and a distance changes no faster than the point it is read at. The bound is on the displacement,
not on the length of the curved path, so no term in $t_"left"^2$ is needed. A solid that fills the same space as the
turning solid through the step is left out (the carry keeps the particle out of the one, so out of the other), and with
no time left nothing moves and nothing is tested. A box of half size 0.5 m turning at (0, 0, 1) rad/s on a fixed floor
that touches its bottom, and a particle at rest on its side 0.05 m above the floor: hit at 0, $|bold(v)_"local"| =
(0.5 + "tol") cos(t_"left"\/2)$ and $r = 0.6727$ m, so the test fails for $t_"left" >= 0.0426$ s: a step of 0.1 s is too
close to call, one of 0.04 s carries. Known limit: two flush boxes turning together cannot be crossed at their seam,
since a turning solid has no bounding surface and the carry sweeps nothing; within $"tol"$ of both, every step length is
too close to call. So is a particle resting on the floor against a paddle that turns through it, or in the crease of a
paddle and its shaft. The failure says so: `can_shorter_step_cure` is false when the carry starts at the start of the
step and the other solid is within the window $"tol" + "tol"\/16$, and true otherwise, since the bound shrinks with
$t_"left"$.

At the end the particle moves once more off every surface it is closer to than $"tol"$, at the end pose, as at the
start: every solid, touched or not, since a move off the touched ones alone could push it into another (an upright
beside a ball), and since a sweep may have brought it within $"tol"$ of a solid it never touched. When there is no such
point the particle stays. Then the end check of @sec-contact-tolerance runs against every solid. On any failure the
result is left unchanged, and the failure context names the solid by its stable `solid_id`, never by its index in the
array, with a length: the depth $-d$ for a start too deep inside, the distance $-(s_"plate" p_z + "half_thickness")$
beyond a committed plate, the end distance $d$ for an end too close, and 0 otherwise. `MoveParticles` adds the
particle's id.

@fig-sweep-hit-slide draws one step (this paper's numbers). A flat solid with normal (0, 0, 1) rises at 0.5 m/s,
friction 0.25, $T = 1$ s. The particle starts 1.2 m above the surface with `for_this_step` (2.5, 0, −1.5) m/s and
`for_next_step` (1.5, 0, −2.5) m/s (the y parts are 0 and left out of the figure). The gap $1.2 - "tol"$ closes at 2
m/s, so the hit is at $0.6 - "tol"\/2$ s, at $x approx 1.5$ m. `for_this_step` approaches at −2 m/s with sideways speed
2.5 m/s: friction takes 0.5 m/s and leaves (2, 0, 0.5) m/s. `for_next_step` approaches at −3 m/s with sideways speed 1.5
m/s: friction takes 0.75 m/s and leaves (0.75, 0, 0.5) m/s. The sweep starts again with (2, 0, 0.5) m/s, which moves
exactly as fast as the surface along the normal: the resting surface is not hit again, and the particle slides for 0.4 s
to $x = 2.3$ m, $"tol"$ above the surface at its end height of 0.5 m. If the solid reports its reaction, the change of
`for_next_step` is (−0.75, 0, 3) m/s.

#figure(
  sweep-hit-slide-figure(),
  placement: top,
  caption: [One step against a rising flat solid. The sweep stops one tolerance above the surface as it is at the
    moment of the hit; each velocity gets its own response; the slide rides up with the surface. The tolerance is
    drawn as 0.12 m so it shows, which moves the drawn hit to 0.54 s.],
) <fig-sweep-hit-slide>

#procedure(
  [`MoveParticle`, one particle for one step],
  <proc-move-particle>,
  breakable: true,
  inputs: [`start_position`, both velocities, the solids in ascending `solid_id`, `step_duration`, `friction`,
    `start_overlap_tolerance`, `contact_tolerance` and the particle's `plate_side`.],
  outputs: [The end position, both velocities after the response, the kind, the record of the first hit, the hit
    count and the reaction.],
  fails: [a bad input; a start too deep inside a solid, on the wrong side of its plate, or in a narrow gap; too close
    to call, for one of the seven reasons named in the text. The result is then unchanged, and the failure names the
    solid by its `solid_id` (never its index) with a length.],
  ([Check inputs], [Every value finite, `step_duration` $> 0$, `friction` $>= 0$, `contact_tolerance` $> 0$,
    `start_overlap_tolerance` $>= 0$, solids in strictly ascending `solid_id`, and, for a committed particle, a
    `plate_side` that names a plate among the solids. Otherwise fail with "bad input".]),
  ([Classify the start], [For each solid in array order, at the start as given: fail when the particle is more than
    $"tol"$ beyond the other face of its committed plate, then when $d < -$`start_overlap_tolerance`. Move the start
    once to the rest gap of every surface closer than $"tol"$, of every solid (each closed side of a domain box on its
    own): the smallest change meeting every shortfall, solved again from each iterate, at most $2^22 "tol"$; fail
    with "starts in narrow gap" when there is none. When the start as given was inside a solid, or either velocity
    approaches an active surface at the moved start (below 0, or the rounding of a spinning surface), apply one joint
    response at time 0 as in step 4, with the record of the first such surface in array order; the kind is "started
    inside solid" when the start was inside.]),
  ([Find the first hit], [@proc-find-first-hit from the current position along `for_this_step` for the time left,
    with the solids sampled at the time already used and, after the first response of the step, the stricter
    touching rule for every solid. With no hit, advance by `for_this_step` times the time left and go to step 5.]),
  ([Joint response], [Fail on a fifth hit. Move to the hit, nothing more. Read the active surfaces: those of every solid
    within $"tol" + "tol"\/16$ of the particle, except a solid passed at a bounding surface's level, normals read
    afresh, and the surface hit with its own normal; drop exact copies, sort by value, group into directions; fail with
    "too many hits" past eight directions or 16 surfaces. Fill the record if it is empty and count one hit. For each
    velocity: with one active surface, the response with that solid's velocity and `friction` times `friction_scale`;
    with several, when it approaches one beyond its bound, the smallest frictionless change, then the friction from each
    used direction's push (the single-surface response for one, the stick or slip toward one solid velocity, or the mean
    over the orders), then, when the result approaches an active surface or the solids move differently, a second
    frictionless change from the velocity plus the friction. With no change, stick to the surface approached fastest.
    Fail with "squeezed" when a stick still approaches a surface, a frictionless velocity is faster than 64 times the
    largest speed involved, or, with several surfaces, the bound times the time left exceeds $"tol"\/64$. Charge each
    push and friction share of `for_next_step` to its solid, in ascending solid index, when it reports its reaction;
    fail on a second reacting solid. Raise each velocity's approach bound. A solid that does not turn: go to step 3 for
    the time left. A turning solid (never a sphere, nor a cylinder that only spins about its axis, nor a flat solid or
    plate that only spins about its normal): skip the response when the hit is at 0 just after a response and within
    $"tol" + "tol"\/16$ (the same moment, read already); fail if another solid $j$ is within the closing bound of the
    text, carry the rest of the step in its axes, and go to step 5.]),
  ([Settle and check the end], [At the end pose, move the particle once to the rest gap of every surface of every
    solid closer than $"tol"$, as at the start; when there is no such point, leave it. Fail when any solid is at
    $d < "tol"\/2$; otherwise write the result.]),
)

= The grid <sec-grid>

The grid is the fixed scaffolding the simulation computes on. Space is cut into cubic cells: the pressure lives at
cell centres, and each part of the velocity lives on the cell faces it crosses. Cells may have different sizes, each
size half the one before, and only the parts of space that hold material are kept, in cell blocks of 4 × 4 × 4
cells. The grid also answers the one geometric question a particle asks it: which faces are near this position, and
how much weight does each get?

The grid never looks at physics. It owns no physical field: velocity, mass, pressure and the open area of a face
belong to the modules that compute them, which keep them in value buffers laid out by the grid (@sec-cell-blocks).
Which faces a particle may use is the caller's choice, passed as a mask (@sec-nearby-faces). Every material uses
the same faces and the same weights: liquids, snow, springy solids and gas markers, as Stomakhin et al. [18] put
varied materials on one staggered grid. Materials that do not mix are separate material sets, each with its own
values on the same faces.

== Where values live

Each cell carries one pressure, at its centre. Each face carries one part of the velocity: the part along the axis
the face is normal to. A face normal to X carries the x part, a face normal to Y the y part and a face normal to Z
the z part (@fig-staggered-grid). Papers call this a staggered grid, or the marker-and-cell grid of Harlow and Welch
(1965). The flow through a face, which the pressure solve balances, is then read where it is kept, with no average
of neighbouring values, and the pressure difference of two cells acts on the face between them.

Every face has one fixed orientation: its normal is +axis. The cell on its minus side is its `cell_low`, the cell on
its plus side its `cell_high`. A value kept on a face is the velocity part along +axis, so a positive value is
flow out of `cell_low` into `cell_high`, whatever the code that reads it.

#figure(
  staggered-grid-figure(),
  placement: auto,
  caption: [Pressure at the cell centre, each velocity part on the faces normal to its axis. In the slice (X to the
    right, Z up) every face carries its value along +axis, so the cell on its low side and the cell on its high
    side are fixed by the face alone.],
) <fig-staggered-grid>

== Cells of mixed sizes <sec-cell-sizes>

A cell has a size level $l$: 0 for the biggest cells, then 1, 2 and so on, at most 16 size levels in all
(`kMaxSizeLevels`). Its width is

$ h_l = h_0 / 2^l, $

where $h_0$ is the `biggest_cell_width`. A grid's frame (`GridFrame`) gives $h_0$, the world position of the low corner
of the cell with coordinate (0, 0, 0), and how many size levels the grid uses, from 1 to 16; the last of them holds the
smallest cells. The origin is finite, $h_0$ is finite and positive, and the smallest width $w_"min" = h_0 \/ 2^(L - 1)$,
for $L$ size levels, is a normal double, at least $2^(-1022)$: every halving down to it is then exact. A cell is named
by its size level and its integer coordinate (`CellCoord`), counted in cells of its own size level: the cell of size
level $l$ and coordinate $(i, j, k)$ covers $i h_l <= x < (i + 1) h_l$ from the frame's origin, and the same along Y and
Z. Each coordinate lies between $-(2^18 - 1)$ and $2^18 - 1$ (`kMaxCoord`), at every size level; a cell beyond is
`kCoordOutOfRange`. Cells of different size levels are aligned by construction: the cell $(i, j, k)$ of size level $l$
covers exactly the eight cells $(2i + a, 2j + b, 2k + c)$ of size level $l + 1$, with $a$, $b$ and $c$ each 0 or 1. Its
cell eighth, $a + 2b + 4c$, says which of the eight a small cell is. Wang, Sun and Zhu [6] solve the pressure on a grid
of this shape, which papers call an octree.

A grid is described by one list: its active cells, the cells that exist and are not split, in any order. They carry
the values. A big cell is either active or split into all eight of its small cells, its sibling cells, each of them
active or split in turn; a lone small cell without its siblings is `kSiblingCellMissing`. A cell listed twice, or a
cell listed with a bigger cell that holds it, is `kCellsOverlap`. The active cells therefore fill the space they
cover once, with no gap inside a split cell.

*Splitting near the coordinate limits.* A split cell needs its eight small cells in range, so a cell can be split only
when each of its coordinates lies between $-(2^17 - 1)$ and $2^17 - 1$, at every size level. Two consequences follow.
A cell of size level 1 or more at $-$`kMaxCoord` lies in a big cell at $-2^17$, whose small cells reach $-2^18$: no
valid list holds it, and the check reports `kSiblingCellMissing` without naming that small cell, since no id can. And a
cell of size level $l$ at $c$ holds cells of size level $m$ only when one of its cells of size level #box[$m - 1$], from
#box[$c dot 2^(m - 1 - l)$] to #box[$(c + 1) dot 2^(m - 1 - l) - 1$], can be split. For example, a cell of size level 0
holds cells
of size level 15 only between $-8$ and $7$ on each axis, and at $-8$ not at its low corner, whose cell of size level 14
lies at $-2^17$. A scene that needs small cells farther out moves the frame's origin or uses larger biggest cells.

*The size-step rule.* Two active cells that touch, by a face, an edge or a corner, differ by at most one size level.
A grid that breaks it is `kSizeStepRuleBroken`, which names both cells. One size level is the rule for two reasons.
The side of a big cell then meets at most four smaller cells, its quarters, so a face is one face piece or four
(@sec-face-pieces). And the faces near a particle come from at most three size levels, and their number has a proven
ceiling, so the list of one particle lives in a fixed array on either processor (@sec-nearby-faces). A grid that
needs a faster change of size closes it with cells of the size levels between.

Which active cell holds a position is one formula. Per axis, the coordinate in the smallest cells is
$floor((x - "origin") \/ w_"min")$, and the search walks down from the cell block of size level 0 through the
split cells to the active one (`FindCellAt`). A cell owns its low sides and not its high sides. A position that is
not finite, or whose coordinate lies outside the range a size-level-0 id can name, is in no cell, before any integer
conversion. Since this is the only definition of "inside", a particle one rounding step from a cell side is placed
in the same cell by every module.

The difference and the quotient are each rounded once, to within $2^(-53)$ of their value relatively, so the coordinate
never decreases as $x$ grows, and a position farther than about $2^(-52) |x - "origin"|$ from every side lies in its
exact cell. A nearer one may land in the cell on either side, and even the side as computed may land below it: the error
grows with the distance from the origin, not with $|x|$. Where $c w_"min"$ and the side $"origin" + c w_"min"$ are both
doubles, as with origin 0 and $h_0 = 1$ m, a position on the side gives exactly $c$ and lies in the cell above; with
origin 0 and $h_0$ a power of two nothing else rounds. In every frame a negative quotient of at most $2^(-1075)$ in
size, a position within $2^(-1075) w_"min"$ below the origin, rounds to $-0$ and lies in cell 0, not $-1$. No second
test recovers the exact side. There the side is no double, so nothing exact exists to compare with, and a second test
would be a second definition of "inside", which the window quarters of @sec-nearby-faces, taken from the same quotient,
would not share. A search that starts from a block near the position, the particle's block at the step before, finds the
same cell: it climbs to that block's block of size level 0, makes at most two moves through the neighbour tables
(@sec-cell-blocks) and otherwise searches, so it only saves the binary search.

== Face pieces <sec-face-pieces>

Between cells of two sizes, a side is not one face. The +X side of a big cell beside four small cells is four face
pieces, each the whole −X side of one small cell and one quarter of the big side (@fig-face-pieces). The grid keeps
face pieces, never whole sides, with three rules:

+ *One identity.* A face piece is named by its `FacePieceId`: its axis, its size level and the coordinate of the cell
  place on its high side at that size level. The id does not depend on which other cells exist.
+ *One area.* A face piece is kept at the size level of its smaller cell and has that cell's face area, $h_l^2$.
+ *Kept once.* Every face piece exists exactly once, in exactly one cell block. A value on it therefore has exactly
  one writer, and the flow through a big side is the sum over its face pieces (`FindFacePieces` lists the up to 24
  face pieces of a cell's six sides).

Each cell block (@sec-cell-blocks) has, for each axis, five planes of 4 × 4 face places at its own size level: plane
0 is the low side of its first layer of cells along that axis, plane 4 the high side of its last. A face place is a
face piece when the two cell places beside it are:

/ active and active: `kBetweenCells`, two cells of one size;
/ active and inside a bigger cell: `kBetweenCells`, the small cell's whole side and one quarter of the big cell's
  side;
/ active and absent: `kGridEdgeLow` when the active cell is on the high side, `kGridEdgeHigh` when it is on the low
  side. What lies beyond is not the grid's to say: the pressure solve and the solids decide what such a face means.

Every other face place is `kNotAPiece`. A place between an active cell and a split one is not a face piece: the four
face pieces of that side live one size level down, at the size level of the small cells. So a face piece is always
kept at the size level of its smaller cell.

Plane 4 of a cell block and plane 0 of the block of the same size level on its high side are the same places in space.
When that block exists, the face piece is kept there, in its plane 0, and plane 4 of the first block is `kNotAPiece`.
Plane 4 holds a face piece only where no block of the same size level lies on the high side. This rule makes "kept
once" hold across blocks.

*Geometry of a face piece.* A face piece of size level $l$ along an axis, whose high cell place has the coordinate
$c$, lies on the plane $c h_l$ from the origin along that axis; its centre is at $(c' + 1\/2) h_l$ on each other axis,
for that axis's coordinate $c'$, and its area is $h_l^2$. Its `cell_low` and `cell_high` are the cell places beside it
at size level $l$, or, where such a place lies inside a bigger cell, that bigger active cell one size level up. The
distance between their centres along the axis, which a pressure difference across the face piece is divided by, is
half the width of each: $(h_"low" + h_"high") \/ 2$. For the four face pieces of a big cell's side it is
$h_(l - 1) \/ 2 + h_l \/ 2 = 3\/4 h_(l - 1)$, measured along the axis from the big cell's centre, whatever the
quarter. At the grid's edge only one cell is there, and the distance is half its width. In a grid piece, a
`kOutsidePiece` whose other cell lies in a block not loaded gives only half the width of the loaded cell: the grid
piece's tables cannot know whether the missing cell is of the same size level or one bigger, so that number is no
distance between two cells.

*The face pieces of one cell.* `FindFacePieces` lists the face pieces of an active cell's six sides, in ascending index
order. On each side it reads the face place of the cell's own size level that the side lies on; plane 4 is plane 0 of
the block of the same size level on the high side, when that block exists. When that place holds a face piece, the side
is that one face piece: beside a cell of the same size, beside a bigger cell, or at the grid's edge. Otherwise the place
across the side is split, and the side is the four face pieces of its small cells that face the cell, found where they
are kept, plane 4 included. By the size-step rule a side is one face piece or four, so a cell has at most
$6 times 4 = 24$ face pieces (`kMaxCellFacePieces`).

*The cells that touch one cell.* `FindTouchingCells` lists the touching cells of an active cell: the active cells that
share a side, an edge or a corner with it, in ascending index order. It reads the 26 places of the cell's size level
around it. An active place is one touching cell. A place inside a bigger cell, or with no block of its size level, gives
the active cell one size level bigger that covers it, listed once though it may cover up to four of the 26 places. A
split place gives its small cells next to the cell: four across a side, two across an edge, one across a corner. The
size-step rule makes them active and leaves no smaller cell there. Every cell that touches the cell is found this way. A
cell one size level bigger is aligned to pairs of places on each axis, so one that touches the cell covers at least one
of the 26 places. A cell one size level smaller lies inside one of them. The size-step rule leaves no other size. No
place gives more cells than a split place would, so a cell touches at most $6 times 4 + 12 times 2 + 8 times 1 = 56$
cells (`kMaxTouchingCells`), reached when all 26 places are split.

Both bounds hold whatever the tables say, so the two lists fit fixed arrays on either processor even for tables that
contradict themselves. A place that holds no active cell, an index of no place and the tables of no grid give empty
lists. For example, a big cell whose only other cells are the eight small cells of the split cell on its +X side
touches the four small cells beside that side and has nine face pieces: its five other sides whole and the four
quarters of that side.

*The cells around an edge.* `FindCellsAroundEdge` gives the cells around one of the 12 edges of an active cell, for the
viscosity solve. The edge is parallel to the third axis of two axes the caller names, on the side of each that a
quarter number picks. The cell is the first of four places; the others are the places of its size level across the
first axis, across the second, and across both. A place is given only when it holds an active cell of the cell's
size. A flag says whether every cell around the edge has that size: a split place, or a place inside a bigger active
cell, clears it; an absent place, at the grid's edge, does not. Where no block of the cell's size level lies, the
place is inside a bigger cell when the bigger block's place there is active, and absent otherwise. Two equal axes, an
axis that is not x, y or z, a quarter outside 0..3, a place without an active cell, an index of no place and the
tables of no grid give the empty result.

#figure(
  face-pieces-figure(),
  placement: auto,
  caption: [Left: the side of a big cell that four small cells touch is four face pieces, each with its own value.
    Middle: the same in a vertical slice, where two of the four show; each face piece is kept with its small
    cell. Right:
    cells two size levels apart may not touch.],
) <fig-face-pieces>

== Cell blocks <sec-cell-blocks>

Only the parts of space that hold material are kept, in cell blocks: 4 × 4 × 4 cell places of one size level, as Wang
et al. [5] and Fei, Huang and Gao [15] keep sparse grids on the GPU. A block exists when at least one of its places
holds an active or a split cell. Blocks therefore exist at every size level above a small cell, about 14 % more blocks
than the active cells alone would need ($1\/8 + 1\/64 + dots.h = 1\/7$) when the smallest cells fill a large, compact
region; a layer one block thick needs about a third more ($1\/4 + 1\/16 + dots.h = 1\/3$). Each place has a state
(`CellState`): active; split; inside a bigger cell, covered by an active cell one size level bigger; or absent.

A block holds 64 cell places, 240 face places (3 axes × 5 planes × 16) and 125 corner places (the 5 × 5 × 5 lattice
of its corners). An index counts places across blocks: the cell place $(x, y, z)$ of block $b$ is
$64 b + (4z + y) times 4 + x$, the face places of block $b$ start at $240 b$, axis by axis, and the corner place
$(x, y, z)$ of block $b$ is $125 b + (5z + y) times 5 + x$.

*The fixed order.* Blocks are listed in one order everywhere: by the low corner, measured in widths of a size-level-15
cell, by $z$, then $y$, then $x$, and then the bigger cell (the smaller size level) first. Cells are ordered the same
way. With Z up, a run of consecutive blocks is a horizontal layer of the grid. The order depends only on the cells,
never on the order of the input list or of the work, so every table built from it is the same on every run.

*Neighbour tables.* For each block the grid keeps its 27 neighbours of the same size level (ordered by their offset in
z, then in y, then in x, with "none" where no block is), its bigger block (the block of the next bigger cells that
covers it, size level $l - 1$; none at size level 0) and its 8 smaller blocks, by cell eighth. These tables and the
sorted list of block ids are the grid's whole spatial index: a search is a binary search in the block ids followed by
moves through the tables.

*Layouts.* A rewrite needs these exactly; the sources are `grid_ids.h`, `grid_tables.h`, `cell_corners.h` and
`nearby_face_weights.h`.

- The bits of an id, from bit 63 down. A cell id and a cell block id: bit 63 set, bits 61 to 62 zero, bits 57 to 60 the
  size level, bits 38 to 56 the coordinate $k$, bits 19 to 37 the coordinate $j$, bits 0 to 18 the coordinate $i$.
  A face piece id: bit 63 zero, bits 61 to 62 the axis plus 1 (X 1, Y 2, Z 3), then the same size level and
  coordinate bits, the coordinate being that of the face piece's high cell. A coordinate $c$ is stored as $c + (2^18 -
  1)$ in 19 bits, so $-(2^18 - 1)$ to $2^18 - 1$ are 0 to $2^19 - 2$; the last value, $2^19 - 1$, stands for $2^18$, the
  high side of the last cell. Every cell id has bit 63 set and every face piece id an axis of 1 to 3, so the id 0 is
  never valid.
- The face places of a block, by block $b$, axis $a$ (X 0, Y 1, Z 2) and the plane $p$ along the axis (0 to 4, plane $p$
  being the low side of the cell place $p$ of the block, so plane 4 is the block's high side): the face place is
  $240 b + 80 a + q$, where, with $x$, $y$, $z$ the local coordinates, $x = p$ for X, $y = p$ for Y and $z = p$ for Z,
  and $q = (4 z + y) times 5 + x$ for X, $q = (5 z + y) times 4 + x$ for Y, $q = (4 z + y) times 4 + x$ for Z.
- The stored values. `CellState` is one byte: absent 0, inside a bigger cell 1, active 2, split 3. `FacePieceKind` is
  one byte: not a piece 0, between cells 1, grid edge low 2 (an active cell on the high side only), grid edge high 3
  (an active cell on the low side only), outside the piece 4 (only in a grid piece: a between-cells face piece whose
  other cell lies in a block not loaded).
- The neighbour tables, for block $b$. The 27 same-size-level neighbours are at $27 b + ((d_z + 1) times 3 + (d_y + 1))
  times 3 + (d_x + 1)$ for the offset $(d_x, d_y, d_z)$ with each of $d_x$, $d_y$, $d_z$ in ${-1, 0, 1}$, entry 13
  being the block itself. The 8 smaller blocks are at $8 b + e$, with $e = x + 2 y + 4 z$, each of $x$, $y$, $z$ being 0
  for the low half of the block and 1 for the high half along that axis. Every entry is the index of a block or the none
  value $2^32 - 1$ (`kNoIndex`), which no index of a place, block or corner ever equals.
- The mask of a nearby-face list is four 64-bit words; bit $i mod 64$ of word $floor(i \/ 64)$ set means that face
  $i$ of the list is kept. A list holds at most 216 faces in ascending face place index.
- The 8 corners of a cell: corner $k$ is on the high side along X where bit 0 of $k$ is set, along Y where bit 1 is set,
  along Z where bit 2 is set, and on the low side where the bit is clear, so corner 0 is the low corner and corner 7
  the high one. The 4 corners of a face piece: of the two axes across the face piece, the lower first (Y and Z for an
  X face piece, X and Z for Y, X and Y for Z), corner $k$ is on the high side of the first where bit 0 of $k$ is set and
  of the second where bit 1 is set.
- The cells around an edge: for a cell and two different axes, the edge is parallel to the third axis, on the high
  side of the first axis where bit 0 of the quarter number (0 to 3) is set and on the high side of the second where
  bit 1 is set, the low side otherwise. Entry 0 is the cell. Entry $k$ of 1 to 3 is the place of the cell's size level
  moved across the first axis where bit 0 of $k$ is set and across the second where bit 1 is set, to the side the
  quarter names, so entry 3 lies across both.

*The state of a place whose block does not exist.* The state of a cell place of a block that exists is the one stored.
A place just beyond a block (local coordinate $-1$ or 4 on one axis) lies in the same-size-level neighbour block when
that block exists, and then has the state stored there. When that block does not exist, no cell of this size level lies
there, and the place is inside a bigger cell when an active cell one size level bigger covers it, and absent
otherwise. The cover is found through the bigger block: the block is the low or the high half of its bigger block along
each axis, on the outer side of the half the covering place lies in the bigger block's neighbour of the same size level
on that side (none gives absent), and on the inner side in the bigger block itself. Only an active bigger cell covers:
a place inside a bigger cell covers nothing one size level down. A size-level-0 block has no bigger block, so such a
place is absent; a neighbour beyond $plus.minus(2^18 - 1)$ has no entry, so nothing lies beyond the low limit, and
beyond the high limit only a bigger cell. Every rule of the grid that reads the cell beside a place or an edge, the
face piece kinds and the cells around an edge among them, reads this state.

*Id versus index.* An id (`CellId`, `CellBlockId`, `FacePieceId`) names a place and a size in space; the same cell has
the same id in every grid version, and the id 0 is never valid. An index (`CellPlaceIndex`, `FacePlaceIndex`,
`CornerPlaceIndex`, `CellBlockIndex`) is a position in the arrays of one grid version: it depends on which blocks
exist, and after the cells change, the same cell may sit at another index. A value kept across a change is found again
by its id (`FindCellPlace`, `FindFacePlace`).

*Grid versions.* Each time the set of active cells changes, the new grid gets the next version number. Version 0 means
"bound to no grid"; a built grid has version 1 or more. Values carry the version of the grid they were laid out for,
and a function that takes values and a grid checks that the two agree.

*Buffers built once.* A grid version is built without allocating. `BuildGridBuffers` allocates once, for a room of
`max_cell_blocks` blocks, every array a grid version needs; `BuildGrid` fills them with the tables of one version
(@proc-build-grid), and the buffers then belong to that grid. `TakeBuffers` gives them back for the next version. The
temporary arrays a build needs, the builder buffers (`GridBuilderBuffers`), belong to the caller, who lends one set to
several grid buffers on one processor; no operation on a built grid reads them. The room comes from the run's plan,
and a grid that outgrows it is `kTooManyCellBlocks`, after which the run raises its limits. Value buffers
(`CellValues`, `FaceValues`, `CornerValues`, `CellBlockValues`: one value per cell, face or corner place, or per block)
are built once with room for the same number of blocks. `ApplyGridVersion` binds them to a new version: it records
the version and the block count, and their contents become unspecified until the owning module fills them again.
A function of another module that takes values and a grid compares the values' version and block count with the grid's
and fails with `kWrongGridVersion` when they differ. A grid piece has the whole grid's version, so values loaded for one
piece are bound again at every load. `ReadValues` and `WriteValues` are the only copies between value buffers and CPU
memory: they take the bound part only.

*Reading a grid back.* `ReadGrid` is the one explicit copy of a grid's tables, for tests, tools and a caller that
accepts a transfer from the GPU. It copies the used part of the five tables (the block ids, the 27 neighbours, the
bigger block and the 8 smaller blocks of each block, the 64 cell states and the 240 face piece kinds), 456 bytes per
block, into the front of CPU buffers the caller supplies, and returns a grid on the CPU with the same frame, version
and counts. Only the first `cell_blocks` blocks of each array are copied, so what lies beyond them in the destination
is unspecified. The room of the destination may differ from the source's. It fails with `kBadInput` for a grid that
holds no tables or for buffers that are moved from or not on the CPU, with `kTooManyCellBlocks` when the
destination's room is below the grid's block count, and with `kRunOnCallFailed` when a read from the GPU fails; after
a failure before the copy nothing is written.

*Ranges and border.* A stage works on a range: a run of consecutive blocks in the fixed order (`CellBlockRange`).
`BuildRanges` cuts the grid's blocks into consecutive ranges of at most a given number of blocks: every block is in
exactly one range, every range but the last has that number of blocks, and a grid of no block gives no range; a number
of 0 is `kBadInput`. It
writes only values kept in blocks of the range, and it may read values of the range and of its border blocks. Since
every face piece is kept in exactly one block, every value has one writer. A run in batches loads only the range and its
border into a grid piece, where every neighbour entry naming a block not loaded reads as none. The border is defined by
that piece: the border of a set of blocks at a width is the smallest set of blocks outside it such that every reader of
that width, run from any place kept in the set (an active cell, a face piece or a corner place) on the tables of a piece
holding exactly the set and its border, gives the answer it gives on the whole grid. So the border holds every block a
reader reads, on the way or as a result, not only the blocks of the places it returns.

At the width `kTouchingCells` a stage may call, from an active cell of the set, `FindTouchingCells`, `FindFacePieces`
of the cell and of each cell touching it, `FindCornerPlaces`, `FindCellsAroundEdge`, `FindCellAt` for a position in
the cell's closed box, and `FindNearbyFaces` for a position that `FindCellAt` gives to the cell (a cell owns its low
sides, so a position on its high side belongs to the cell beyond, whose nearby faces may lie one step further); from
a face piece, its two cells (`FindCellLow`, `FindCellHigh`), its corners, and, for `ParticlesToGrid`, which adds
into each face piece from the particles of the cells that can list it, the cells of `FindCellsNearFace` at most one
size level bigger than the face piece: a cell two size levels bigger never lists it, since `FindNearbyFaces` keeps
face pieces within one size level of the particle's cell; from a corner place, its position. The width
`kFourCellWidths` adds, from a face piece, every cell near it (@sec-face-search) and every block that
`BuildFaceSearch` lists for it. That list depends on the block of the start and not on which of its face pieces is
the start, and `FindNextFace` reads only the blocks of the list, so a radius below 4 reads fewer blocks and is
covered. A stage calls these readers from places kept in the set only, never a lookup by id; from a border place it
needs a stacked layer.

The border at `kTouchingCells` holds what a face piece of the range needs to weigh a particle, given the particle's
sums (`NearbyFaceSums`); it does not hold what is needed to make the sums. A particle's list holds face pieces of the
cells that touch its own cell, and those can lie beyond the near border of another range. Example: the cells $[0, 1)$
and $[1, 2)$ are active, and $[-1, 0)$ and $[2, 3)$ are split. The range of the block of $x$ in $[2, 4)$ holds the
face piece at $x = 2$. A particle of $[0, 1)$ near $x = 0.95$ lists it, and also the face piece at $x = -0.5$, which
is not in that range's border (unit test `ParticleSums_NeedAFaceBeyondTheNearBorder`). So the piece holds the touching
border of its touching border, and the sums of a particle are made in the piece, for the particles of the range and of
the first touching layer; no stage carries them from one range to another. And each particle is handled by the range
that holds `FindCellAt` of the exact position its weights use: a particle grouped at an old position and moved since
is grouped again first.

In a grid piece, a reader called for a place outside what the rule covers gives none, the same answer as the edge of the
grid. For a position outside the cells of the range, `FindCellAt` may give a border cell, when the piece was built
with a border that reaches it, or no cell, when no loaded block holds it; for no cell `FindNearbyFaces` says
`kPositionOutsideGrid`, as for a particle that left the grid. A piece cannot tell the two apart, so a stage must not
rely on either answer for a place outside its range, and keeps each particle inside the closed boxes of the cells of
its range. There is also no reader from a corner place to the cells that have it as a corner: a
stage that computes a corner value from the cells around it needs those cells' blocks, which the border does not
promise. The pressure solve and the solids keep values at corners (@sec-cell-blocks) and must write a corner from the
cell that owns it, or add that reader to the rule.

Three examples show what a border of returned places alone would miss. A face piece between a small cell and a
bigger cell is kept at the small cell's size level, at plane 0 of the block above when the small cell sits at local 3
of the block below (@sec-face-pieces): a stage that writes the face piece and reads its two cells reads the block
below, which may hold no cell touching a cell of the set. A corner is kept at the smallest size level whose lattice
holds the point: a stage that writes a cell's value and reads its corners reads the block that keeps them, which may
hold no cell touching that cell. And the readers walk through bigger blocks: `FindCellAt` walks down from the
size-level-0 block through every bigger block of the cell it finds; `FindCellLow`, `FindCellHigh` and
`FindTouchingCells` reach a bigger cell through the bigger block of their own block; `FindTouchingCells` and
`FindFacePieces` reach small cells through the block that holds the split place, and `FindFacePieces` of a cell
touching the set reads the block of the small cells across its split side even when the face pieces it lists are kept
in the next block. With 2 size levels and the size-level-0 cells of coordinates 0 to 3 on each axis, all active but
those of coordinates 0 to 2, which are split, every place a reader returns from the size-level-1 block $(0, 0, 0)$ is
kept at size level 1, yet `FindCellAt` finds no cell in a piece without the size-level-0 block. So the border holds
every bigger block, up to size level 0, of each block of the set and of each block read. A few of them lie on no
walk; the rule takes them rather than tell, reader by reader, which bigger blocks a walk passes.

Each block can be asked from its own side (`ComputeIsBorderBlock`), through the grid's neighbour tables and the
readers themselves: whether one of its active cells, face pieces or corner places is read from a place of the set, or
whether a block under it is in the set or read. Each relation is reversed exactly. Touching is symmetric; a face piece
is on a side of exactly its two cells, so `FindFacePieces` of a cell is the reverse of `FindCellLow` and
`FindCellHigh`; a corner of a cell of size level $l$ is kept at size level $l$, $l + 1$ or $l + 2$, so the cells that
can have a corner kept in a block of size level $m$ are the 307 places of size levels $m - 2$ to $m$ whose boxes meet
the block's, and `FindCornerPlaces` run forward on those that the set reads says which corners land in the block. The
face search is reversed through its three position rules: for a block $X$ of the same size level as the start's block
$S$, $S$ is one of the 27 positions around $X$; for $X$ one size level bigger, $S$ lies under one of them; for $X$ one
size level smaller, $S$ is one of the 27 positions around the bigger block of $X$. A first look at the blocks around
$X$, at most two size levels away, skips the blocks that no reader of the set reads directly. The same set comes
forward, one place at a time (`ApplyCellPlaceReadMarks`, `ApplyFacePlaceReadMarks`): each place of the set runs its
readers and marks every block they read, with its bigger blocks; marks are only ever set to 1, so places marked at
once cannot conflict, and the marked blocks outside the set, in index order, are the border. A pass that runs several
stages on one load needs stacked borders: the border of its last stage around the range, then the border of the stage
before around the range plus that border, and so on. The buffer form of `FindBorderBlocks` does one layer per call, in
`BorderSearchBuffers` built once: it sets one mark byte per block to 0 (a mark left from an earlier call would add a
block silently), runs the marking functions from every place of the range and of the layers so far, and lists the
marked blocks outside the range. Every block of the layers so far is marked through its own cell places, so the list
holds them without a merge, and the list of one call is the next
call's layers so far. On the GPU the same call is a forward pass of launches in one stream. One thread resets the status
and one thread per block clears its mark. One thread per entry of the layers so far offers its failure key with an
integer atomic minimum: an entry not above the one before it, at or above the block count, or inside the range. One
thread per place of the set (304 per block: 64 cell places and 240 face places, the range's blocks first) runs the
marking function and stops at once when a key was offered. A place is a 32-bit number, so a set may hold at most
14,128,181 blocks; a call with more fails with `kTooManyCellBlocks` before anything is written, on both processors,
since a larger place would wrap onto a low one and its reads would go unmarked. The places run in launches of at most
2,048 blocks of the set each, one after the other, each waited for: a dense block costs the card about 70 to 270
microseconds, and a single launch over a range of 100,000 blocks would pass the 2 seconds after which the display driver
of Windows ends a GPU function. The marks do not depend on the order of the places, so the launches change no result; a
launch that fails stops the ones after it and writes no list. The marking threads write only the byte value 1, with
plain stores, to marks that no thread reads: a marking function writes the whole chain of bigger blocks every time and
tests no mark, and a byte store leaves the neighbouring bytes unchanged, so the marks after the launch are those of
any order of the places. The marks are never set for the set beforehand. The scan is a later launch, so it starts
after every mark was written: one thread per block writes 1 for a marked block outside the range (0 for every block
after a failure, so the prefix sum adds no word of an earlier call), an exclusive prefix sum gives each listed block
its place, and one thread per block writes itself there and the total into the status. Only the status comes back, so
the list is the CPU's, in index order. The thread that runs the marking functions keeps their results (the touching
cells, the cells near a face, the corners and, at four cell widths, a face search) as locals, so it needs a stack
above the driver's default of 1,024 bytes per thread, which the driver holds for every resident thread outside the
run's memory; the memory plan counts it as a driver stack entry. In a run in one piece the range is every block and
the border is empty. A sum over the grid that is not a sum per destination is one partial sum per block, kept in the
fixed block order, then added by @proc-tree-sum, so a total is the same in one piece and in any cut into ranges.

*Grid pieces.* A grid piece (`GridPiece`) is one range of a whole grid with its border, built as a grid of its own for
a run in batches. It lists its blocks in the whole grid's fixed order, never the range first. The border blocks lie
before or after the range, so the range is a run of the piece too, and a sum per destination visits the blocks it reads
in the same order as in the whole grid. The piece copies the whole grid's tables block by block. A neighbour that was
not loaded becomes "none"; a `kBetweenCells` face piece whose other cell lies in a block not loaded becomes
`kOutsidePiece`; and a plane-4 place stays `kNotAPiece` when its high neighbour exists in the whole grid but was not
loaded, so a grid piece never has a face piece that the whole grid does not have. The piece map says, for each block of
the piece, its index in the whole grid, and the range keeps both spellings: as a run of the piece and as a run of the
whole grid. Each entry of the map and of the tables is written from the loaded block alone, so no sort is needed.

*Grid pieces on the GPU.* The buffer form builds the piece of a GPU whole grid on the GPU, from the whole grid's tables
and a border list that stay there. The border list is already ascending and every loaded item has a place of its own, so
the build needs no sort and no prefix sum: six launches in one stream, each after the one before has ended, and each
thread writes places that no other thread of its launch writes. One thread resets the status record. One thread per
border entry offers its failure key (an entry not above the one before it, at or above the whole grid's block count, or
a block of the range) with an integer atomic minimum, and adds 1 to a count when its entry lies below the range, so the
count is where the range starts in the piece. One thread per loaded item writes the piece map entry at the place
`ToPiecePlace` gives its item. One thread per piece block copies its id and translates its 36 neighbour entries by a
binary search of the piece map. One thread per cell place copies the state and adds 1 to the active cells of its size
level with an integer atomic add. One thread per face place writes the kind, and each thread adds its face pieces to the
record with one atomic add. A thread of a launch after the first stops at once when an earlier launch left a failure
key, so a bad border list writes no array; only the record comes back, and the CPU reads it once. A place of the piece
is a 32-bit number: a room holds at most 17,895,697 blocks, so the 240 face places of every block stay below
$2^32 - 1$ and no product of a block count and a place count wraps. The counts are sums of integers, so they do not
depend on the order of the threads, and the tables equal the CPU builder's byte for byte.

*Where a corner is stored.* The pressure solve and the solids keep values at cell corners. A corner is a point of the
5 × 5 × 5 lattice of every block whose box holds it, sides included, so one point can be a lattice point of several
blocks: two blocks of one size level that share a side, or blocks of two size levels. It is stored once. Among the
blocks of the grid whose lattice holds the point, it is stored in a block of the smallest cells (the largest size level
value); and among several blocks of that size level, in the one that comes last in the fixed order (the highest $z$,
then $y$, then $x$: the block on the high side, as for face plane 4). The size level counts whether or not a cell of
that block touches the point. A corner of a small cell in the middle of a big cell's side or edge therefore belongs to
the small cells only, and so does a corner of the big cell that no small cell touches, when it lies on the lattice of a
block of the small cells.

`FindCornerPlaces` gives the 8 corners of an active cell, bit 0 of the corner number for the high $x$ side, bit 1 for
high $y$, bit 2 for high $z$, and the 4 corners of a face piece, which are those of its smaller cell on that side. For a
cell of size level $l$ it looks, from size level $min(l + 2, L - 1)$ up to $l$, at the up to 8 blocks of that size
level around the point with `FindCellBlock`, and stops at the first size level that has one. No block of a smaller size
level can hold the point on its lattice. A block of size level $m$ is the box of one place of size level $m - 2$; for
$m >= l + 3$ the point can lie on that box only as one of its corners, and the block exists only when that place is
split, so by the siblings rule an active cell of size level $m - 1$ or more has the point as a corner. That cell touches
the cell of size level $l$, and the size-step rule gives $m <= l + 2$. A grid piece holds some of the whole grid's
blocks, so the bound holds there too. At size level $m$ the point's coordinate $p$, in cells of size level $m$, is an
integer, and the blocks whose lattice holds it are $floor(p\/4)$ on each axis, and $floor(p\/4) - 1$ as well when $p$
is a multiple of 4. The cell's own block holds the point, so the search ends at the cell's size level at the latest.
Two cells that share a corner each start at or beyond the size level that stores it, and neither goes past its own
size level, whose block holds the point: they find the same corner place. A place that holds no active cell or no face
piece, an index of no place and the tables of no grid give no corner, and `ComputeCornerPosition` gives $+infinity$ on
each axis for an index of no place; a caller tells such an index by the index, since a real corner of a frame whose
positions overflow gives $+infinity$ too. A corner place belongs to one set of tables: on a grid piece's border a
corner may be stored at another size level than in the whole grid, so values are matched between a grid piece and the
whole grid by position or id, never by corner place.

`ComputeCornerPosition` gives a corner place's position, origin $+ m h_l$ on each axis, for the integer coordinate $m$
of
the lattice point at its block's size level $l$: one product and one sum, as for a cell centre. The same point at size
level $l + j$ has the coordinate $m 2^j$ and the width $h_l \/ 2^j$, so the product is the same number, rounded the same
way. One point has one corner place, so it has one position, with the same bits on the CPU and the GPU.

For example, in a grid of one size level with cells of width 1 m, origin 0, and the cells $(3, 0, 0)$ (block 0) and
$(4, 0, 0)$ (block 1), the corner at $(4, 0, 0)$ m is lattice point $(4, 0, 0)$ of block 0 and $(0, 0, 0)$ of block
1; it is stored in block 1, at corner index 125. With the cell $(3, 0, 0)$ alone it is index 4. In the grid of a big
cell $(0, 0, 0)$ of size level 0 beside the eight small cells of $(1, 0, 0)$, block 0 is the size-level-0 block and
block 1 the size-level-1 block, which covers 0 to 2 m. The point $(1, 0.5, 0.5)$ m is the low corner of the small cell
$(2, 1, 1)$: lattice point $(2, 1, 1)$ of block 1, index $125 + 32 = 157$, none of the big cell's corners. The big
cell's corner at $(1, 0, 0)$ m is index 127, the low corner of the small cell $(2, 0, 0)$ too, and its corner at
$(0, 0, 0)$ m is index 125, though no small cell touches it: every corner of the big cell is stored in block 1.

#procedure(
  [`BuildGrid` on the CPU, the tables of one grid version],
  <proc-build-grid>,
  breakable: true,
  inputs: [the frame, the version (1 or more), the active cells in any order, and grid buffers with lent builder
    buffers.],
  outputs: [a grid that owns the buffers: the block ids in the fixed order, the neighbour tables, the cell states,
    the face piece kinds and the counts.],
  fails: [the first failure by step, then by position: bad input, a coordinate out of range, overlapping cells, a
    missing sibling cell, a broken size-step rule (both cells named), too many cell blocks. Nothing is returned; the
    buffers stay with the caller. No step allocates.],
  ([Check frame, version and ids], [Every frame value finite, $h_0 > 0$, 1 to 16 size levels, a smallest width of
    at least $2^(-1022)$, version 1 or more; one list, its count within its buffer (else bad input); at most the room's
    cell places (else too many cell blocks, before any id is read); then every id valid, of a frame size level, each
    coordinate within ±`kMaxCoord`.]),
  ([Sort, find overlaps], [Copy the ids into the builder buffers and sort them in the fixed order. Fail when a cell
    is listed twice or a bigger listed cell holds a smaller one.]),
  ([Mark split cells, check siblings], [Every bigger cell that holds an active cell is split. Each active cell checks
    that its seven siblings exist, active or split; when it is eighth 0 it adds the split cell one size level up and
    checks that cell's siblings, and so on up while the added cell is eighth 0 too.]),
  ([Size-step rule], [Every two touching active cells differ by at most one size level. Each pair is checked at its
    smaller cell, so a broken pair is reported once.]),
  ([Blocks and their count], [Every block that holds an active or split cell, sorted into the block-id table in
    the fixed order. Fail with too many cell blocks when the active and split cells exceed 64 times the room, or the
    blocks exceed the room.]),
  ([Neighbour tables], [For each block, its 27 neighbours of the same size level, its bigger block and its 8 smaller
    blocks, by binary search in the block ids.]),
  ([Cell states], [Each cell place: active, split, inside a bigger cell, or absent.]),
  ([Face piece kinds], [Each face place from the states of the two cell places beside it, a place of a block that does
    not exist having the state of @sec-cell-blocks (@sec-face-pieces); plane 4 is
    `kNotAPiece` where the block of the same size level on the high side exists.]),
  closing: [On the GPU, the same steps run in parallel through the same shared rules (@proc-build-grid-in-parallel),
    and give the same tables byte for byte.],
)

*Counting without tables.* A run's room, the `max_cell_blocks` of its buffers, is planned before any buffers exist:
the plan counts the cell blocks of the scene and sizes the buffers from that count. Building the tables to count
them would need buffers sized by the very number asked for; sized for the worst case of one block per cell, they
would cost about 1.1 kB per active cell. So `ComputeGridCounts` counts from the sorted ids alone
(@proc-count-grid), in one CPU array of 8 bytes per active or split cell, at most 9.2 bytes per active cell. It makes
the checks of `BuildGrid` without the length check and the block check, since no room exists yet. It states the face
rule of @sec-face-pieces a second time, from the places beside each cell instead of from built tables, and tests compare
its counts with those of built grids. Every place beside a cell is found by integer arithmetic on its coordinate. A
place beyond the coordinate limit of its own size level, outside ±`kMaxCoord`, holds no cell of that size level, and
its small cells lie beyond the limit of theirs. No id is made for such a place, since the id would name another cell.

#procedure(
  [`ComputeGridCounts` on the CPU, the counts of a list without its tables],
  <proc-count-grid>,
  inputs: [the frame, the version (1 or more) and the list of $n$ active cells in CPU memory, in any order.],
  outputs: [`GridCounts`: the cell blocks, the active cells in all and per size level, and the face pieces.],
  fails: [the first failure of steps 1 to 4 of @proc-build-grid: bad input, a coordinate out of range, overlapping
    cells, a missing sibling cell, a broken size-step rule. Out of memory when the copy cannot be allocated (the bytes
    asked are reported). Never too many cell blocks, since there is no room yet.],
  ([Check and sort the list], [Copy the $n$ ids into one array with room for $n + floor(n\/7)$ ids, and run steps 1
    to 4 of @proc-build-grid on the copy, without the length check, siblings included. The copy is then in the fixed
    cell order.]),
  ([Count the active cells], [One pass over the copy: the active cells of each size level and their total.]),
  ([Count the face pieces], [One active cell at a time. Beside each of its six sides, the place of the cell's own
    size level is _active_ when a cell of that size level is listed there, and _split_ when one of the four small
    cells of that place that touch the side is listed (the size-step rule makes all four active). Each lookup is a
    binary search in the sorted ids, made only for a coordinate in range at its own size level. The low side counts
    one face piece unless the place is split. The high side counts one unless the place is active (that cell counts
    the piece on its low side) or split (its small cells count theirs). A place inside a bigger cell and an absent
    place both leave one face piece with the cell, so the count needs no lookup of the bigger cell.]),
  ([Count the blocks], [Append the split cells that each active cell adds (its big cell when it is eighth 0, and
    on up while the added cell is eighth 0 too), sort every id by the key of its block (@sec-parallel-build), and
    count the runs of equal block ids.]),
)

== The weight curve

A particle passes values to the faces near it, and reads values back from them, with weights. The weight of a face
along one axis is the weight curve of the distance $t$ from the particle, in cell widths:

$ Q(t) = cases(
  3\/4 - t^2 & "if" |t| < 1\/2,
  (3\/2 - |t|)^2 \/ 2 & "if" 1\/2 <= |t| < 3\/2,
  0 & "otherwise",
) \
Q'(t) = cases(
  -2 t & "if" |t| < 1\/2,
  -(3\/2 - |t|) "sign"(t) & "if" 1\/2 <= |t| < 3\/2,
  0 & "otherwise",
) $ <eq:weight-curve>

Papers call it the quadratic B-spline. It is zero at and beyond 1.5 cell widths, and its slope $Q'$ is continuous.
For faces one width apart it has three sums that hold wherever the particle is: for any $t$, over every integer $k$,

$ sum_k Q(t - k) = 1, quad sum_k (k - t) Q(t - k) = 0, \
  sum_k (k - t)^2 Q(t - k) = 1\/4. $

The weights of faces of one size therefore add up to 1, their mean is the particle's own position, and their spread
along each axis is a quarter of a cell width squared. In three dimensions the weight is the product of the curve on
the three axes, $Q(d_x) Q(d_y) Q(d_z)$, and the three sums hold axis by axis. For example, at $t = 0.4$ the three faces
at offsets $-1.4$, $-0.4$ and $0.6$ get $Q = 0.005$, $0.59$ and $0.405$, which add up to 1.

== Nearby faces and their weights <sec-nearby-faces>

Each axis has its own faces, so a particle has three lists of nearby faces, one per axis, each with its own weights,
as Ding, Shinar and Schroeder [2] do on a staggered grid. Where every cell around the particle has one size, a list
holds 27 faces with the weights of the curve. Near a change of size, a solid or the liquid surface, faces of other
sizes enter the list or some faces are left out, and the weights must follow: they are scaled to add up to 1, and the
fit of how the velocity varies around the particle is measured from the faces actually kept. @proc-nearby-face-weights
lists the steps for one position and one axis; this part explains them, with $h$ the width of the active cell that
holds the position $bold(x)_p$ and $bold(x)_f$ the centre of a face piece $f$.

#procedure(
  [`FindNearbyFaces` and `ComputeNearbyFaceWeights`, the nearby faces of one axis and their weights],
  <proc-nearby-face-weights>,
  inputs: [the grid's tables, a position $bold(x)_p$, an axis, a cell block near the position, and the caller's
    kept mask.],
  outputs: [`NearbyFaceWeights`: the candidates, the mask, $W$, $bold(G)$, $bold(m)$, $S$, its inverse, the fit and
    `is_complete` (all 27 faces kept, all of the cell's size; false when the fit is `kNone`).
    For each kept face, `ComputeFaceWeight` gives $hat(w)_f$, the offset, the offset from the mean and the weight's
    change.],
  fails: [no active cell holds the position (`kPositionOutsideGrid`), or more candidates than the list's 216 places
    (`kInternalFault`, a broken table); the list then has no face.],
  ([Find the cell], [Find the active cell that holds $bold(x)_p$; $h$ is its width and $l$ its size level.]),
  ([List the candidates], [The face pieces of this axis that belong to the cell or to a cell touching it, of size
    level $l - 1$, $l$ or $l + 1$, whose centre satisfies $-1.5 h < x_f - x_p <= 1.5 h$ on each axis, tested in
    whole quarter widths: $n_p - 5 <= n_f <= n_p + 6$ with $n_p$ the position's quarter of the cell, clamped to 0 to
    3, and $n_f$ the face centre's, both counted from the cell's low corner. List them in ascending face index.]),
  ([Leave faces out], [The caller clears the bits of the faces it may not use. The grid never looks at physics.]),
  ([Raw weights], [For each kept face, $w_f$ and $bold(g)_f$ of @eq:scaled-weights.]),
  ([Sums], [Over the kept faces in list order: $W = sum w_f$ and $bold(G) = sum bold(g)_f$. If $W <= 0$, no kept
    face has weight: the fit is `kNone`, every weight, change, mean and spread is zero, and steps 6 to 9 do not run,
    so nothing divides by $W$.]),
  ([Scale], [$hat(w)_f = w_f \/ W$ and its change $(bold(g)_f - hat(w)_f bold(G)) \/ W$. The weights add up to 1
    and their changes to 0.]),
  ([Mean], [$bold(m) = sum hat(w)_f (bold(x)_f - bold(x)_p)$; each face's offset from the mean is $bold(x)_f -
    bold(x)_p - bold(m)$.]),
  ([Spread], [$S$ of @eq:weighted-spread, in m².]),
  ([Fit], [Factorise $S \/ h^2$ by Cholesky. If a pivot is at most
    `kMinPivotShare` times the trace or is not finite, or $W$ is below `kMinWeightSum`, it is `kMeanOnly`;
    else `kFull`, with $S^(-1)$.]),
)

*Candidates.* The candidates are the face pieces of the axis that belong to the cell holding the position or to a
cell touching it, whose own size level is at most one away from that cell's, and whose centre lies within one and a
half cell widths of the position on each axis, from just above $-1.5 h$ up to and including $+1.5 h$:
$-1.5 h < x_f - x_p <= 1.5 h$. The low end is open and the high end closed because a cell owns its low side. The
choice is made in whole quarter widths, never on rounded distances. On each axis, the quarter of the cell that holds
the position, $n_p = floor(4 q) - 4 c$ with $q = (x_p - "origin") \/ h$ and $c$ the cell's coordinate, clamped to 0 to
3, fixes a window twelve quarter widths long. The floor and the subtraction of whole numbers are exact, so no rounding
enters after the division. The face centre is counted in quarter widths of the cell from the cell's low
corner, an integer $n_f$ found from the ids alone, and the face is a candidate when $n_p - 5 <= n_f <= n_p + 6$. Every
face centre of the three size levels lies on that quarter lattice, so the integer test loses nothing, and both
processors make the same choice. Among cells of one size the window holds exactly three planes of faces on every
axis. Along the face's own axis the faces sit at $n_f = 4k$, and the window holds $-4$, 0 and 4 for $n_p$ of 0 or 1,
and 0, 4 and 8 for $n_p$ of 2 or 3; across it they sit at $n_f = 4k + 2$, and the window always holds $-2$, 2 and 6.
So every position has 27 faces, at a cell side, at a cell centre or at a corner alike, and a face exactly $1.5 h$ away
has weight zero. The candidates are listed in ascending face index.

*How many.* Among cells of one size a position has 27 candidate faces on each axis. Where cell sizes change it has
more: 76 when all 26 neighbours are split, and 124 in the largest case known, a cell whose eight corner neighbours and
six of its edge neighbours have its own size while every other neighbour, and everything beyond, is one size level
smaller. 124 is the exact maximum where only two cell sizes meet. No valid grid can pass 212. To see why, count in
quarter widths from the cell's low corner. The smallest candidate is a square of half a cell width. A candidate lies
on a face of the cell or of a cell that touches it, so along the axis it sits on one of at most six planes inside the
window, and across each of the two other directions it covers at least one of at most six half-width places inside
the window. A smallest piece is one such place. A bigger piece has its centre in the window, so the place one
quarter to one side of that centre is in the window too, and the piece covers it. Faces of one axis never overlap, so
no two candidates share a place: at most 6 × 6 × 6 = 216. Four of those places can hold no face: the 2 × 2 places of
the plane through the cell's own middle, $n_f = 2$, which lie inside the active cell. That leaves 212.

The list has room for 216 faces per axis (`kMaxNearbyFaces`), and the kept mask has one bit per place in the list, in
four 64-bit words. Running out of room would mean a broken table, not a grid: it is reported as an internal fault
(`kInternalFault`) and never overruns the list.

*Leaving faces out.* The caller clears the bits of a mask (`NearbyFaceMask`) for the candidates the particle may not
use: a face on the other side of a plate, a face inside a solid, a face with no value. The grid never looks at
physics; the mask is the caller's. Hu et al. [3] leave out grid values across a cut in this way, so that material on
the two sides of a thin solid does not exchange momentum.

*Scaling.* The raw weight of a kept face is the curve's product times its area in cell faces, $"area"_f \/ h^2$: 1
for a face of the cell's own size, 1/4 for a smaller face, 4 for a bigger one. Its change with the particle's position
follows from the slope. The raw weights and their changes are added over the kept faces in list order, and each is
divided by the sum:

$ w_f = Q(d_x) Q(d_y) Q(d_z) "area"_f / h^2, quad bold(d) = (bold(x)_f - bold(x)_p) / h, \
  bold(g)_f = -"area"_f / h^3 vec(Q'(d_x) Q(d_y) Q(d_z), Q(d_x) Q'(d_y) Q(d_z), Q(d_x) Q(d_y) Q'(d_z)), \
  W = sum_f w_f, quad bold(G) = sum_f bold(g)_f, \
  hat(w)_f = w_f / W, quad (partial hat(w)_f) / (partial bold(x)_p) = (bold(g)_f - hat(w)_f bold(G)) / W. $
<eq:scaled-weights>

The scaled weights $hat(w)_f$ add up to 1, and their changes add up to 0, whatever was left out.

*Mean and spread.* The mean offset $bold(m)$ is the weighted mean of the faces' offsets from the particle, and the
weighted spread $S$ (m², symmetric) measures how far the kept faces spread around that mean:

$ bold(m) = sum_f hat(w)_f (bold(x)_f - bold(x)_p), \
  S = sum_f hat(w)_f (bold(x)_f - bold(x)_p - bold(m)) (bold(x)_f - bold(x)_p - bold(m))^T. $ <eq:weighted-spread>

Each face's offset from the mean, $bold(x)_f - bold(x)_p - bold(m)$ (`offset_from_mean`), is the one used in fits and
in writes. The fit of how the velocity varies around the particle, as Jiang et al. [1] make it, needs the inverse of
$S$. It is
computed by a Cholesky factorisation of $S \/ h^2$, and the result has one of three outcomes (`NearbyFaceFit`):

/ `kFull`: weights, mean and an invertible spread: a fitted velocity change can be computed.
/ `kMeanOnly`: the weights are valid but the kept faces are too few or too flat to fit a change: a pivot of the
  factorisation is at most $10^(-12)$ times the trace (`kMinPivotShare`), or $W$ is below 0.1 (`kMinWeightSum`).
/ `kNone`: $W <= 0$: no kept face has weight, and the particle cannot read or write the grid on this axis.

*The complete case.* When all 27 faces of one size are kept, the curve's sums give $W = 1$, $bold(G) = 0$, $bold(m) =
0$ and $S = h^2\/4$ times the identity, up to rounding (@fig-nearby-faces). The inverse spread is then $4\/h^2$ times
the identity, the constant a uniform grid uses in place of the inverse. Here the inverse is always measured from the
faces kept, so the uniform case is the special case of one rule and never a separate path in the code.

A transfer uses the weights this way, per axis, with $v_f$ the value on face $f$, $bar(v) = sum_f hat(w)_f v_f$ the
weighted mean of the values, and $bold(m)$ the mean offset. The fitted change, one matrix row, is
$bold(r) = (sum_f hat(w)_f (v_f - bar(v)) (bold(x)_f - bold(x)_p - bold(m))^T) S^(-1)$; the value at the particle is
$v_p = bar(v) - bold(r) dot bold(m)$; and a particle writes $v_p + bold(r) dot (bold(x)_f - bold(x)_p - bold(m))$ to
face $f$ with weight $hat(w)_f$. Since the weighted offsets from the mean add up to zero, the written momentum is
exactly the particle's. The exact change of the read value with the position is
$sum_f v_f (partial hat(w)_f) / (partial bold(x)_p)$.

The values must be centred, $v_f - bar(v)$, where the fit is computed. In exact arithmetic the centred row equals the
row made from $v_f$ alone, because $sum_f hat(w)_f (bold(x)_f - bold(x)_p - bold(m)) = 0$. In doubles that sum is
about $10^(-16) h$, not 0, so a value $v$ on every face adds $v$ times it to the moment, and the inverse spread
magnifies it: the row of a field of values about $v$ is off by about $10^(-16) kappa v \/ h$, with $kappa$ the condition
number of $S$, whatever the field's slope. Centred, the error is that of the field's variation over a cell width. For
example, on a unit grid with the position $(2.5 - 2 dot 10^(-6), 2.5, 2.5)$ and only the 9 faces at $x = 2$ and the 9
at $x = 1$ kept, $kappa$ is near $6 dot 10^10$; for the field $1 + bold(b) dot (bold(x)_f - bold(x)_p)$ the row from
the raw values is off by $8 dot 10^(-6)$ in length, and the row from the centred values is right to
$5 dot 10^(-16)$.
Offsets are differences of absolute positions, so their error grows with the distance from the frame's origin, about
$2 epsilon |bold(x)|$; the fit magnifies it by $kappa$, and at 1300 m with 3 m cells a fitted value was off by
$4 dot 10^(-12)$.
A face can also compute the weight one particle gives it (`ComputeFaceWeight` with the particle's sums for the
face's axis, `NearbyFaceSums`: $W$, $bold(G)$ and $bold(m)$), with the same bits as the particle's own list. The
face decides by the rule of the list whether the particle's list holds it: the face is a face piece of the
particle's cell or of a cell touching it, of a size level within one of the cell's, with its centre in the window of
the position. The window alone is not the rule, since it also admits face pieces of the small cells of a split place
that lie beyond the cells touching the particle's. A face the list does not hold gets weight 0. The face cannot see
the particle's kept mask: it gives a listed face the weight it would have had if the particle had kept it, so the
caller asks only about faces the particle's mask keeps, which means a mask whose rule the caller can apply to the
face alone.

*Properties.* These hold for every grid and every mask whose fit is not `kNone`:

- Constants are reproduced for any kept set: the weights add up to 1.
- Linear fields are reproduced whenever the fit is `kFull`. For $v_f = a + bold(b) dot (bold(x)_f - bold(x)_p)$, the
  fitted matrix row is $bold(b)$, because the weighted offsets from the mean add up to zero and $S S^(-1)$ is the
  identity, and the value at the particle is $a$.
- Weights are never negative, and are zero only for a face exactly $1.5 h$ away on some axis, where the curve is zero:
  a candidate's other offsets lie strictly inside the curve's range, and every area is positive.
- Weights jump when a particle changes cell across a size change: the width $h$, the candidates and the area factors
  all follow the cell that holds the particle. This is a known open question of the method, the force passed between
  cells of different sizes.

#figure(
  nearby-faces-figure(),
  placement: auto,
  caption: [The nearby faces of the X axis in a vertical slice. Left: a particle in a big cell beside smaller cells,
    with a plate on its other side. Faces beyond the plate are left out (hollow); each kept face is a dot whose area
    is its weight. The weights move the mean (arrow) toward the kept faces, and the spread (dashed ellipse) is measured
    from them. Right: with 9 faces of one size all kept (27 in three dimensions), the mean offset is 0 and the spread
    is $h^2\/4$ on every axis: the dashed circle has radius $h\/2$.],
) <fig-nearby-faces>

=== Cells near a face and the face search <sec-face-search>

Two readers start from a face piece instead of a particle. `FindCellsNearFace` lists the cells near a face piece: its
`cell_low`, its `cell_high` and the cells touching either, in ascending index order. Every cell whose particles can
list the face piece as a nearby face is among them, since a particle's candidates are face pieces of its own cell and
of the cells touching it. Some listed cells can never list it: a cell touching a bigger `cell_low` may be two size
levels bigger than the face piece. In a built grid each of the two cells touches the other, so the list has at most
$57 + 57 - 2 = 112$ cells (`kMaxCellsNearFace`). Tables that contradict themselves could break that, so the list stops
at 112 and never passes its array. The largest count known is 82: two cells of one size beside each other, with all 34
places of their size level around the pair split.

A face search (`BuildFaceSearch`, then `FindNextFace` until it gives no face) walks, in ascending face index, the face
pieces of the start's axis whose size level is one bigger than the start's, the same or one smaller, and whose centre
lies strictly within $r$ widths $h_l$ of the start's centre on each axis, $r <= 4$ (`kMaxFaceSearchRadius`). A larger
radius is taken as 4, and a radius that is not above 0, NaN included, finds nothing. The test is exact: both centres
are integers in quarter widths of $h_l$, and the distance on each axis is compared with $4 r$. Two face pieces of one
size level therefore find each other or neither, in any frame and on both processors. For example, in a grid of one
size level, radius 1.5 around a face piece finds the $3 times 3 times 3$ face pieces of its axis centred on it. The
start itself is one of the face pieces the walk gives, whenever the radius is above 0.

The search reads the blocks at three sets of positions around the start's block $B$, of size level $l$: the 27
positions $B + d$ of size level $l$, the 27 positions of size level $l - 1$ around $floor(B\/2)$, and the 8 positions
of size level $l + 1$ under each of the first 27, at most 270 blocks (`kMaxFaceSearchBlocks`). The positions are fixed
whether or not a neighbour exists. These blocks hold every face piece the search can find. Count in widths $h_l$.
Along the axis the start lies from $4 B$ to $4 B + 4$, plane 4 included, so a face piece within 4 widths lies strictly
between $4 B - 4$ and $4 B + 8$. It is kept in the block of its high cell place, or at plane 4 of the block below, so
its plane lies in that block's range, sides included. A block of size level $l$ two positions from $B$, one of size
level $l + 1$ outside $2 B - 2$ to $2 B + 3$, and one of size level $l - 1$ two positions from $floor(B\/2)$ all lie
too far. The same holds across the axis, where the centres lie strictly inside the blocks.

Face pieces two or more size levels away are never found, for two reasons. Toward smaller cells: a cell one size level
smaller is half as wide, the next a quarter, and so on, so face pieces of any smaller size level can lie within 1.5
widths of a face piece. A search over every smaller size level would read a number of blocks with no bound: it could not
keep its state in a fixed array on the GPU, and a grid piece would have no finite border for it. Toward bigger cells the
cost is bounded, at most 8 more blocks per size level within 4 widths, so leaving them out is a choice: one rule for
both directions, size levels $l - 1$ to $l + 1$, the size levels of a particle's candidates above, so the search loses
no face piece that a particle in a cell near the start could use. In a grid piece the search reads the blocks at these
positions that the piece holds, and finds their face pieces only.

== Memory per block <sec-grid-memory>

Every array of a grid version has room for `max_cell_blocks` blocks, so its memory is counted per cell block. Each
array is one memory piece of the run's reserved block (@sec-run-memory) and one entry of the memory estimate
(@sec-memory-estimate), listed in the order the builders take their memory pieces. @tab-grid-memory gives the
entries. The five tables are the grid itself, 456 bytes per block, about 7.1 bytes per cell place. The builder buffers
are what a build needs while it runs. The CPU builder sorts the cell ids in place and needs nothing else; the GPU
build also keeps sort keys, two orders and the working buffers of @proc-stable-order, whose `OrderBuffers` take 6 bytes
per item and 4,096 bytes more on the GPU. Three of its entries hold one more item than the cell places, because a prefix
sum writes its total after the last entry: hence the 4 bytes once of each order, and the 6 bytes once of the order
buffers. A GPU grid keeps nothing in CPU memory: the only value that comes back from a build on the GPU is its status
record.

#figure(
  align(left, {
    set par(justify: false)
    set table(inset: (x: 0.6em, y: 0.33em))
    table(
      columns: (1fr, auto, auto, auto),
      align: (left, left, right, left),
      table.hline(stroke: 0.6pt),
      table.header([*Entry*], [*Counted per*], [*Bytes per block*], [*Where*]),
      table.hline(stroke: 0.4pt),
      [block ids], [cell block], [8], [run],
      [same-size-level neighbour blocks], [cell block], [108], [run],
      [bigger and smaller blocks], [cell block], [36], [run],
      [cell states], [cell place], [64], [run],
      [face piece kinds], [face place], [240], [run],
      [*grid tables*], [], [*456*], [run],
      table.hline(stroke: 0.4pt),
      [_CPU grid:_ builder buffers: cell ids], [cell place], [512], [CPU],
      [_CPU grid:_ piece map], [cell block], [4], [CPU],
      [*one CPU grid*], [], [*972*], [456 run, 516 CPU],
      table.hline(stroke: 0.4pt),
      [_GPU grid:_ builder buffers: cell ids], [cell place], [512], [run],
      [_GPU grid:_ builder buffers: sort keys], [cell place], [512], [run],
      [_GPU grid:_ builder buffers: order], [given count], [256, and 4 once], [run],
      [_GPU grid:_ builder buffers: second order], [given count], [256, and 4 once], [run],
      [_GPU grid:_ builder buffers: order buffers], [given count], [384, and 4,102 once], [run],
      [_GPU grid:_ piece map], [cell block], [4], [run],
      [_GPU grid:_ build status], [given count], [one record], [run],
      [*GPU builder buffers, one set*], [], [*1,920, and 4,110 once*], [run],
      [*one GPU grid with lent builder buffers*], [], [*460, and one record*], [run],
      table.hline(stroke: 0.4pt),
      [_border search:_ border marks], [given count], [1], [run],
      [_border search, GPU:_ border sums], [given count], [4, and 4 once], [run],
      [_border search, GPU:_ border order buffers], [given count], [6, and 4,102 once], [run],
      [_border search, GPU:_ border status], [given count], [one record], [run],
      [_border search, GPU:_ GPU stack], [given count], [3,600 per resident thread], [driver],
      table.hline(stroke: 0.4pt),
      [`CellValues` of `double`], [cell place], [512], [run],
      [`FaceValues` of `double`], [face place], [1,920], [run],
      [`CornerValues` of `double`], [corner place], [1,000], [run],
      table.hline(stroke: 0.6pt),
    )
  }),
  caption: [The grid's memory per cell block. "Run" is the memory of the processor the run chose, "CPU" always CPU
    memory. Every entry names one array; the bold lines are totals. The value buffers at the end belong to the
    modules that keep values on the grid.],
) <tab-grid-memory>

Border search (`BorderSearchBuffers`) keeps one mark byte per block on both processors. On the GPU it also keeps one
word per block plus one for the exclusive prefix sum of the listed marks, the working buffers of that sum and one status
record: 11 bytes per block, 4,106 bytes once and one record. A CPU run therefore needs 1 byte per block more for border
search, and one set serves every call, since a call sets its marks first.

A run on the GPU keeps two grids, the committed one and the one of the step's try, which share one set of builder
buffers: 2 × 460 + 1,920 = 2,840 bytes per block, plus the 4,110 bytes and two status records once. A grid of
1,000,000 blocks (64 million cell places) and its try therefore take about 2.84 GB. The grid's own GPU functions keep
under the driver's default stack of 1,024 bytes per thread, so the grid's build and check have no entry held by the
driver; the border search has one (`BuildBorderSearchStackEstimate`), which `BuildBorderSearchBuffers` takes on the GPU
so that a card too full for it fails there. The driver keeps one stack, sized for the largest need of any GPU function
launched, so a plan takes the largest of the entries of this kind, not their sum; that rule belongs to the run's
plan, which comes later, and adding the entries counts more than the driver takes. A GPU function that computes
nearby-face weights keeps 1,152 bytes per thread for one axis (a list of 888 bytes, its mask
of 32 and 232 bytes of sums), or 3,456 for three. A call to `FindNearbyFaces` needs 1,216 bytes more while it runs:
the list it builds (888), the touching cells of the cell (228) and its face pieces (100). With three axes held that is
4,672 bytes at the moment of the call, and 5,560 when the caller keeps the returned list apart from the weights. All
are above that default, so the module that calls them counts a stack held by the driver, as contact does for its
particle visit, sized from these numbers plus its own locals.

== Building the tables in parallel <sec-parallel-build>

A run is all CPU or all GPU (@sec-run-on). In a GPU run the list of active cells is made on the GPU, the grid is
built there, and the stages read it there. The cell list never leaves the GPU and no table comes back during a build:
the only value copied to the CPU is the build's status record, which holds the counts or the first failure.
@proc-build-grid is written for one thread that walks the list in order. On the GPU many threads run at once, and a step
whose result depended on which thread came first would give another grid from run to run. So each sequential step
becomes the same five parts: compute a key for each item, put the items in a stable order by that key
(@proc-stable-order), mark the items where something starts, take the exclusive prefix sum of the marks, and let each
marked item write its result at the place its sum gives, a scatter. Each part is one thread per item, or a call of
`BuildStableOrder` or `ComputeExclusivePrefixSum`, whose results do not depend on timing (@sec-stable-order). The only
values threads share are an integer minimum and integer counts, and neither depends on the order in which threads add to
them.

*Numbering the blocks.* Step 5 of @proc-build-grid lists the blocks in the fixed order. In parallel, every active
and split cell takes the key of its block, and the stable order puts the cells of one block side by side, the blocks
in the fixed order. Say the sorted cells, here of one size, lie in the blocks $[A, A, B, C, C, C]$. An entry is
marked 1 when it is the first of its run: the first entry, or one whose block differs from the entry before. The
marks are
$[1, 0, 1, 1, 0, 0]$, their exclusive sums $[0, 1, 1, 2, 3, 3]$, and the total, 3, is the block count. The first
entry of each run writes its block at the index its sum gives: $A$ at 0, $B$ at 1, $C$ at 2. Any entry finds its
block index as its sum plus its mark minus 1. The first entry of a run has the index as its sum and a mark of 1; every
other entry has a sum one past the index, since the run's first entry was counted, and a mark of 0. A mark is a
function of the sorted list alone, so every thread computes it again where it needs it, and no thread waits for
another. @fig-parallel-build shows the same steps on a grid of two sizes with its own list,
$[A, B, B, C, C, C, C]$, where the split cell that its small cells add joins the run of its block.

#figure(
  parallel-build-figure(),
  placement: auto,
  caption: [Numbering the blocks in a vertical slice of a grid of two sizes. Six active cells, numbered in input
    order, lie in three blocks: $A$ and $B$ of the big cells, which the dashed line at $x = 0$ divides, and $C$ of
    the small cells, whose low corner is $B$'s and which comes after $B$ because the bigger cells come first. The
    split cell 6 is added after the active cells. The first entry of each run writes its block; the sums give every
    block its index in the fixed order. Any starting order gives the same marks. In three dimensions the slice has
    four more small cells behind it, which join run $C$.],
) <fig-parallel-build>

*The keys are the fixed order.* The order of blocks and cells is kept because the sort keys are the fixed order
itself, written as three unsigned integers, one per pass of the stable order, the least significant first. For a
coordinate $c$ of a cell of size level $l$, the biased coordinate is

$ b(c, l) = (c + 2^(18 + l)) dot 2^(15 - l) = c dot 2^(15 - l) + 2^33, $

the cell's low corner in widths of a size-level-15 cell, moved up by $2^33$. A cell's key is $16 b(x, l) + l$ in the
first pass, $b(y, l)$ in the second and $b(z, l)$ in the third. After the three passes the cells are ordered by $z$,
then $y$, then $x$, and at one low corner the bigger cell, of the smaller $l$, comes first. A block's key is the same
with the block's low corner, $4 floor(c \/ 4)$, in place of $c$, so every cell of a block has the key of its block.
No key is ever negative, so no negative number is shifted, and both processors compute the same bits with integer
adds and shifts. A valid coordinate is at least $-(2^18 - 1)$, so $c + 2^(18 + l) >= 1$. A block's low corner is at
least $-2^18$, so its sum is at least 0, and 0 only for the lowest block of size level 0. The largest biased value is
$(2^18 - 1 + 2^18) dot 2^15 = 2^34 - 2^15$, so the first pass stays below $2^38$. An id that is not a cell id at
all, such as the id 0, has the largest key, $2^64 - 1$, in every pass, and sorts last. An id of a size level the frame
does not use, or with a coordinate out of range, keeps an ordinary key.

*The first failure.* @proc-build-grid reports the first failure by step, then by position. In parallel each failing item
computes one integer, its failure key, $"step" dot 2^56 + "position" dot 2^8 + "detail"$, and the GPU keeps the smallest
with an integer minimum. The minimum of a set of integers does not depend on the order in which the threads offer them.
The step counts the checks in the order of @proc-build-grid: 1 the ids, 2 overlaps, 3 siblings, 4 the size-step rule,
then 5 the active and split cells against the room's cell places and 6 the blocks against the room, the two checks of
its step 5, and 7 a block that has no bigger block in the list, which no valid list produces and which is reported as an
internal fault with no cell. Step 5 has a second key, with detail 1: more active and split cells than the sort by block
orders, also a state no valid list produces, reported the same way. The position is the index in the input list for
step 1, the place in the fixed cell order for steps 2 to 4, 0 for steps 5 and 6, and the block's index for step 7. The
detail says which sibling is missing, in which of the 26 directions the size-step rule is broken, or which key of step 5
it is. The input checks of P1, the frame, the version, the shape of
the list and its length, come before every keyed check on both processors, so they never take part in the minimum. Each
later step first reads the smallest key and does nothing when an earlier step failed, with one exception: every array
that a prefix sum reads is written in full at every launch, with zeros after a failure, so the sum never reads values
left by an earlier grid or an earlier step. A stable order may still read keys left from before, which cannot make it
fail, and its result is then never used. So no step acts on data that an earlier step found bad. Once the key is known,
one thread runs that check again at that position to name its cells. The CPU runs each step to its end before the next
and scans the positions in order, so it stops at the same failure.

*No cell of an earlier build.* The builder buffers are reused, so they hold the cells of the build before. The split
cells are counted on the GPU, so the CPU does not know how many entries the sort by block must order. It sorts a
count it does know, $min(n + floor(n \/ 7), 64 dot #raw("max_cell_blocks"))$, where $n$ is the number of active
cells: every split cell has eight small cells, each active or split, so there are at most $n \/ 7$ split cells.
Before that sort, every place after the last active or split cell, up to that count, is filled with the id 0,
which is never valid, sorts last and is never marked. Without the fill those places would still hold cells of the build
before, and they would become blocks.

*Why the tables equal the CPU's.* Each table entry is a function of the sorted list, not of the order in which the
work was done. A block's neighbours come from a binary search in the sorted block ids, a cell state from the sorted
cells and the block tables, and a face piece kind from the two cell states beside its place. The CPU builder and the
GPU write every entry through the same shared rules (@sec-run-on), with integers only, and their sorted lists are the
same, since the stable order is. So the tables are the same byte for byte. The counts are sums of integers, kept with
integer adds, which do not depend on the order either. @proc-build-grid-in-parallel lists the twelve steps, each with
what one thread handles. The code numbers them P1 to P12, apart from the steps of @proc-build-grid.

#procedure(
  [`BuildGrid` on the GPU, the tables of one grid version in parallel],
  <proc-build-grid-in-parallel>,
  breakable: true,
  step-prefix: "P",
  inputs: [the frame, the version (1 or more), the list of $n$ active cells in any order in a buffer on the GPU, with
    $n$ as a CPU number, and grid buffers on the GPU with their lent builder buffers.],
  outputs: [the tables of @proc-build-grid in the grid buffers, and the status record, the one value copied back to
    the CPU.],
  fails: [as @proc-build-grid, the failure of the smallest key. No grid is returned, and the buffers stay usable.
    After a failed GPU call their contents are unspecified, and the run stops. A state that no input can produce is
    reported as an internal fault, never as bad input.],
  ([Check the inputs, on the CPU], [The frame, the version, the shape of the list (bad input) and its length,
    as in step 1 of @proc-build-grid: a list of more than $64 dot #raw("max_cell_blocks")$ cells fails with too many
    cell blocks before any id is read and before anything runs on the GPU. Then one thread resets the status record:
    no failure, every count zero. Nothing is written from the CPU.]),
  ([Check the ids, one thread per input cell], [Each id as in step 1 of @proc-build-grid; a bad id offers its
    failure key, step 1 at its input index, to the integer minimum.]),
  ([Sort into the fixed cell order, one thread per input cell], [For each of the three passes, each thread writes
    its cell's key of that pass, and a stable order follows, starting from the order of the pass before. Then the
    thread of place $j$ copies the input cell `order[j]` to place $j$ of the cell ids. A bad id still has a key: the
    sort runs, and its result is never used.]),
  ([Overlaps, one thread per sorted cell], [Each thread first reads the smallest key and returns when an earlier
    step failed, as in every step after this one, except where it writes a value that a prefix sum reads: it then
    writes 0. A cell equal to the one before, or held by a listed bigger cell,
    offers its key, as in step 2 of @proc-build-grid.]),
  ([Siblings, one thread per sorted cell], [The siblings of the cell, and those of the split cells its eighth-0
    chain adds, as in step 3 of @proc-build-grid. A check of a list that is still being split (`CheckSizeStepRule`)
    skips this step.]),
  ([Size-step rule, one thread per sorted cell], [The first of the 26 directions, in $z$, then $y$, then $x$ order,
    in which an active cell two or more size levels bigger touches the cell, as in step 4 of @proc-build-grid.]),
  ([Add split cells and fill the tail of the array], [(a) One thread per active cell writes how many split cells
    it adds, or 0 when an earlier step failed; an exclusive prefix sum gives each its first place and the total.
    (b) One thread reads the total, the split cells, and fails with too many cell blocks (key step 5) when the
    active and split cells pass
    $64 dot #raw("max_cell_blocks")$. Otherwise, when they pass the sort count,
    $min(n + floor(n \/ 7), 64 dot #raw("max_cell_blocks"))$, it reports an internal fault (key step 5, position 0,
    detail 1): the bound $n \/ 7$ rules this out, and the sort of P8 would leave cells out. Both keys are of step 5,
    so every later step does nothing after either. (c) Unless an earlier step or (b) failed, one thread per active
    cell writes the split cells it adds after the $n$ active cells, at $n$ plus its sum. (d) Unless an earlier step
    or (b) failed, one thread per place below the sort count writes the id 0 at every place from $n$ plus the split
    cells on.]),
  ([Sort cells by block and number the blocks], [Three passes of the block keys order the places below the sort
    count; the id 0 sorts last. Sorted entry $j$ is the cell at place `order[j]`, an active cell when `order[j]`
    is below $n$. One thread per sorted entry writes its mark, 0 when an earlier step failed, else 1 for a valid entry
    that is the first of its block and 0 for any other. An exclusive prefix sum of the marks; one thread reads the
    total, the block count, and fails with too many cell blocks (key step 6) above `max_cell_blocks`. Then, unless the
    block count or an earlier step failed, each marked entry writes its block id at its sum, so the block ids come out
    in the fixed order.]),
  ([Neighbour tables, one thread per block], [The 27 neighbours, the bigger block and the 8 smaller blocks, as in
    step 6 of @proc-build-grid. A block of size level 1 or more without its bigger block then offers its key, step 7
    at its index, an internal fault.]),
  ([Cell states, one thread per cell place], [(a) One thread per cell place writes absent. (b) One thread per
    sorted entry writes active for an active cell or split for an added one, at its block index, its sum plus its
    mark minus 1, and its place in the block, and adds 1 to the active cells of its size level with an integer add.
    An entry of the fill writes nothing.
    (c) Two launches, one thread per cell place in each. The first computes the state each place takes, inside a
    bigger cell for a place still absent whose covering place in the bigger block is active, and writes it to the
    sort keys, free after P8; it reads only active marks, and writes no state. The second copies each place's
    answer into its state. No launch reads a place that another of its threads writes.]),
  ([Face piece kinds, one thread per face place], [Each kind from the two cell states beside the place, as in step 8
    of @proc-build-grid. A thread adds up the face pieces of its places and adds the sum to the count with one
    integer add.]),
  ([Counts and status, one thread], [On success, the active cells as the sum over the 16 size levels; on failure,
    the error of the smallest key and the cells its check names. The CPU then copies the status record back: the
    one transfer of the build. On success the buffers belong to the new grid; a record without a failure that counts
    more blocks than the room, or other active cells than $n$, is an internal fault.]),
  closing: [A GPU function that needs a count found during the build, the split cells or the blocks, reads it from
    the status record, so no count comes back during the build: the launches of P9, P10 (a), (c) and P11 are sized
    for the room, P10 (b) for the sort count, and a thread past the count does nothing. Each launch starts only
    once the one before it started. P10 and P11 come after every keyed step, so any key stops them. Steps P1 to
    P4 and P6, then the failure half of P12, are also the check of a list on the GPU before a build; P5, the
    siblings, is skipped there.],
)

== The cell size rule <sec-cell-size-rule>

The grid keeps small cells where the flow needs detail and big cells elsewhere. The cell size rule says, one cell at a
time, how wide that cell should be: its wanted cell width. Two parts of the simulation read it: the step, when it
chooses the active cells of a try (`ChooseActiveCells`), and cell resize, after a committed step (`ResizeCells`). The
grid owns the formulas (`grid/cell_size_rule.h`); the passes that apply them to every cell belong to those modules.

*What a cell knows.* The rule reads a few facts of one cell (`CellSizeFacts`): its depth $d$ below the liquid surface
and its distance $e$ to the nearest solid, both in metres and $+infinity$ when nothing is near; the size $G$ of its
velocity change, in 1/s, how fast the velocity changes per metre around the cell; its cell size factor $f$, a positive
number without unit; and two flags, whether the cell touches an air pocket and whether gas lies in or beside it
(`wants_smallest_cells`). With $w_"floor"$ the width of the smallest size level the settings allow
(`smallest_size_level`) and $w_"max" = h_0$ the width of size level 0, the wanted cell width is

$ w & = w_"floor" quad "if" d < n_"surface" w_"floor" \
    & quad "or" e < n_"solid" w_"floor", "and otherwise" \
  w_"depth" & = w_"floor" max(1, d / (n_"surface" w_"floor")), \
  w_"solid" & = w_"floor" max(1, e / (n_"solid" w_"floor")), \
  w_"shear" & = cases(c_u U_"ref" \/ G & "if" G > 0, +infinity & "otherwise",) \
  w & = max(w_"floor", \
    & quad min(min(w_"depth", w_"solid", w_"shear") f, w_"max")), $ <eq:wanted-cell-width>

The first line keeps the smallest width, whatever the factor, at pockets and gas, within the surface reach and within
the solid reach: for a cell that touches an air pocket, a cell with gas in or beside it, a cell less than $n_"surface"$
smallest widths below the surface and a cell less than $n_"solid"$ smallest widths from the nearest solid. A fact or a
reference speed that is not a number gives $w_"floor"$ too, the side that keeps detail. The surface reach $n_"surface" =
8$ and the solid reach $n_"solid" = 2$ count smallest cell widths, unlike the reach of a solid, and are settings
(`surface_reach_in_cell_widths`, `solid_reach_in_cell_widths`). A negative depth or distance counts as the surface or
the solid. The result always lies between $w_"floor"$ and $w_"max"$.

*Why these terms.* The flow changes fastest over short distances at the surface and beside a solid, so cells there
stay the smallest. Beyond the surface reach or the solid reach, a term grows in proportion to the distance: a cell
twice as deep may be twice as wide. The width then doubles only across $n$ cells of one size, so the number of cells
across any depth is about the same at every size level, and the size changes slowly enough that the size-step rule
(@sec-cell-sizes) rarely has to step in; where the shear term changes fast between neighbours, it does. For example,
with $h_0 = 1$ m and 5 size levels, $w_"floor" = 0.0625$ m: a depth of 1 m gives $0.0625 times 1 \/ 0.5 = 0.125$ m, a
distance of 0.5 m to a solid gives $0.0625 times 0.5 \/ 0.125 = 0.25$ m, and a cell with both gets the smaller,
0.125 m. Away from both, the shear term keeps cells small where the velocity changes over a short distance: a cell is
about as wide as the distance over which the velocity changes by $c_u U_"ref"$. Its factor $c_u = 0.25$
(`shear_width_factor`) is a starting value, to be calibrated against scenes. A liquid that moves as a whole, with
$G = 0$, has no shear term and needs no small cells.

*The reference speed.* The shear term measures a velocity change against

$ U_"ref" = max(u_"max", sqrt(g w_"max")), $

where $u_"max"$ is the largest liquid speed, in m/s, and $g$ the size of gravity, in m/s². The second speed is that of
a gravity wave in liquid as deep as the biggest cell is wide. A nearly still liquid still carries waves at about that
speed, so its small velocity changes are measured against it and do not split cells. The reference speed has no
floor: with zero gravity and a liquid at rest it is 0, so any velocity change above 0 gives a shear term of 0 and the
smallest width, while a velocity change of 0 still gives no shear term.

*The cell size factor.* An artist can ask for more or less detail in parts of the scene with a volume of cell size
factors: a table of positive factors over the scene. A cell reads the smallest factor over its box. Each factor is
stored as a whole number $c$ from $-24$ to $24$, its cell size factor code, and the factor is $f = 2^(c \/ 4)$: four
steps make one doubling, so the 49 factors run from $2^(-6)$ to $2^6$. The table of the 49 factors is computed with no
library function: a power of two, started at $2^(-6)$ and doubled before every fourth factor, times the double nearest
$2^0$, $2^(1\/4)$, $2^(1\/2)$ or $2^(3\/4)$, written as a hexadecimal literal. A double times a power of two is exact
while the result stays in range, here $2^(-6)$ to $2^6$, so every machine holds the same 49 bit patterns. A code
stored outside $-24$ to $24$ reads as the nearest limit, and outside the volume the code is 0, factor 1. A factor
of 0 or below, which no code gives, makes the wanted width the smallest width the settings allow.

The volume (`RefinementFactors`) is usable with 1 to $2^20$ entries per axis, an entry spacing of 0 to 31 (as $m$
below) and 1 to 16 layers that hold data; more layers than 16 read as 16. With a count outside 1 to $2^20$, a spacing
outside 0 to 31, or no layer, every lookup returns code 0. A layer that is missing reads as 0.

The smallest code over any box comes from layers of halved size. Layer 0 holds one code per entry, one entry for every
$2^m$ smallest cells on each axis ($m$ is `entry_spacing_log2`), and layer $L$ has $ceil(n \/ 2^L)$ entries per axis for
$n$ entries of layer 0, each the smallest code over the 2 × 2 × 2 entries of layer $L - 1$ that exist. A cell $s$ size
levels above the smallest size level (the smallest size level minus its own, so $s = 0$ for the smallest cells) is as
wide as $2^s$ smallest cells. If $s <= m$ it lies inside one entry of layer 0, the one at index $floor(i 2^s \/ 2^m)$
for its coordinate $i$ on each axis. Otherwise it reads layer $L = s - m$ at index $i$, an entry that is the smallest
code over exactly the entries its box covers that exist, so a cell reads one entry of the layer whose entries are as
wide as the cell, not every entry its box covers. A negative index, or an index at or beyond the layer's entry count,
gives code 0, as does a layer the volume does not hold. A cell whose box reaches past the last entry of the volume on
an axis, which happens when $(i + 1) 2^L > n$, reads the smaller of that entry and 0, since outside the volume the
code is 0: the smallest code over the whole box holds for every cell, and a positive code never enlarges a cell
that straddles the edge of the volume. A cell inside one entry of layer 0 never reaches outside. The lookup uses
integers only, so every machine reads the same entry. The factor multiplies the width the physics asks for rather
than replacing it, so it scales the rule without hiding it: a factor of 0.5 halves the width wherever the physics alone
allows bigger cells, a factor of 2 doubles it, the clamp still bounds the result, and the cells kept smallest above
stay smallest. A factor of 1 gives the rule's own width bit for bit, since a product by 1 is exact. The table is the
same on every machine, because one formula, written once for both processors, computes it from the scene, so every
machine chooses the same cells.

*The wanted size level.* A cell's wanted size level is the first $l$, from 0 up, with $h_l <= w$, and the last size
level of the frame when none is. It comes from comparing $w$ with a table of the widths $h_l$, never from
$log_2(h_0 \/ w)$ or from $2^(-l)$ by `pow`: those functions may round their last bits differently on the two
processors. The widths of the table are exact halvings (@sec-cell-sizes), and the rule uses only products,
quotients, comparisons, min, max and one correctly rounded square root, in one fixed order with no sum, so no fused
multiply-add can arise. The CPU and the GPU therefore give the same bytes. The rule reads only the facts of its own
cell, so any cut of the grid into batches gives each cell the same size level too. For example, in the frame above,
$w = 0.125$ m gives size level 3, the double just below it gives 4, and 0.2 m gives 3.

*New cells.* When liquid enters space with no cell, the step adds cells there. A new cell borders air, so its depth is
0 and the rule wants $w_"floor"$; later resizes bring it down to its wanted width. The new cells are chosen so that
they obey the size-step rule (@sec-cell-sizes) against the committed grid, and they are the biggest cells that do.

Empty space always comes in whole biggest cells: a place holds no cell only at size level 0. The step fills each empty
biggest cell from the top. It starts with the biggest cell and asks the committed grid two questions about that box:
does a committed cell two or more size levels smaller touch it, and does a committed cell one or more size levels
bigger touch it. When the first answer is yes, the box is split into its 8 small cells and the same two questions are
asked of each of them. When it is no, the box becomes a new cell as it is. A new cell beside a committed cell exactly
one size level bigger obeys the size-step rule, so a bigger neighbour matters only when the box has to be split.

The two answers are read with at most 82 look-ups of the committed grid, with integers only. For the bigger cell, each
of the 26 places around the box, of the box's own size level, is looked up at one position inside it: a touching cell
that is bigger than the box covers the whole place, so one position tells. For the much smaller cell, each of the 26
places is cut into its 8 half-width parts, and the 56 parts that touch the box (4 of a face place, 2 of an edge place,
1 of a corner place) are looked up at one position each. A cell found there that is two or more size levels smaller
than the box shows that the part is split, and then its cells cover the part, so one of them touches the box. This
needs no look-up when two size levels below the box lie past the last size level of the frame. A place or part outside
the range of the cell ids counts as empty. The box must lie in space with no cell.

For example, with $h_0 = 1$ m and 4 size levels, let the size-level-0 cell at (1, -1, 0) be committed, and the
size-level-0 cell at (0, 0, 0) be split into its 8 size-level-1 cells, the one at (1, 1, 0) split into 8 size-level-2
cells, and the one of those at (3, 3, 0) split into 8 size-level-3 cells, all other cells active. The empty biggest cell
at (1, 0, 0), from 1 to 2 m in $x$ and 0 to 1 m in $y$ and $z$, has the part of its neighbour at (0, 0, 0) with $x$ from
0.5 to 1 m, $y$ from 0.5 to 1 m and $z$ from 0 to 0.5 m. Its lowest corner lies in a size-level-2 cell, and
$2 >= 0 + 2$, so the biggest cell must be split. No committed cell is bigger than size level 0, so it has no bigger
neighbour. Of its 8 small cells, the one at (2, 0, 0) touches the size-level-0 cell at (1, -1, 0), one size level
bigger, and no cell of size level 3 reaches below $y = 0.75$ m, so it is not split and becomes a new cell as it is.

A cube can always be filled when the committed grid obeys the size-step rule: no box inside an empty biggest cell has
both facts at once. Take a box $B$ of width $w$ that has to be split, because a committed cell $K$ of width at most
$w/4$ touches it, and suppose a committed cell $C$ of width at least $2w$ touches $B$ too. $K$ lies in another biggest
cell $N$, which is not empty, and $B$ meets $N$ in a face, an edge or a corner $G$. $C$ is aligned to its own width,
which is a multiple of $2w$, while $G$ lies at an end of $B$ that is a multiple of $2w$ too, so $C$ meets $G$ and does
not stop one width $w$ short of it. The committed cell $D$ of $N$ that lies at that point of $G$ therefore touches $C$
or is $C$, so by the rule it is at least $w$ wide, and it covers the place of $B$'s size beside $B$. $K$ touches $D$,
since both reach $G$, and is four times narrower or less, which the rule forbids. Two new cells of one cube obey the
rule between themselves by the same chain: if two touching leaves differ by two size levels or more, the next bigger
cell of the smaller one was split by a committed cell $K$, and the bigger leaf plays the part of $C$, where what bounds
the other cell's width is that it was not split, so no committed cell two or more size levels smaller touches it. So a
box that has to be split never touches a bigger committed cell, and the fill of a cube always succeeds. Both facts at
once would mean that the committed grid breaks the rule, an internal fault of the grid and not a cube that cannot be
filled.

*The start grid.* The grid of the first step comes from the same rule, read from the scene's start shapes instead of
from particles. A cell's depth and distance are taken at its centre minus half its diagonal, a bound that no point of
the cell is below, so no point of the cell wants a smaller cell than the cell gets. The start has no velocity change,
so no shear term. The wanted cells are then closed under the size-step rule: a cell two or more size levels bigger
than a cell it touches is split, again and again, until none is left.

= Particles <sec-particles>

A particle is a small labelled parcel of material. It has a position, a velocity, an amount (a mass and a volume)
and, for snow and springy solids, a memory of how it was deformed. The particles module stores every particle of
every material in one owned structure, `Particles`. It keeps each particle's identity while the arrays are put in
order again, and it is the only place where particles are created, split, merged or removed. A step never edits the
committed particles: it works on a try, and the try either replaces the committed values or is dropped
(@sec-particle-try).

The module does not move particles to the grid or read the grid back, it does not say what a deformation means, and it
does not decide where sources are. Those belong to the transfer, the materials and the step. It also does not own
blob ids: no particle carries one.

== What a particle carries <sec-particle-fields>

Each material of the scene has its own arrays, one value per particle in each. Every material has the arrays `id`,
`position`, `position_when_grouped`, `velocity.for_next_step`, `fitted_velocity_change`, `mass`, `rest_volume`,
`volume_ratio`, `flags` and `size_level`. Inside a try there is also `velocity.for_this_step`, the velocity that moves
the particle in this step, which is made and used inside one try and never committed (@sec-particle-velocities). A
material whose particles may be split and merged also has `merge_wait_passes`, one byte that counts how many passes a
particle has waited for a merge. The other arrays exist only when the material asks for them (@tab-particle-fields).
A liquid pays nothing for the arrays of snow (@fig-particle-fields).

#figure(
  particle-fields-figure(),
  placement: auto,
  caption: [The arrays of each material. A box is an array the material carries. Plain boxes are carried by every
    material; shaded boxes are extra arrays. `plate_side` is carried by a snow that can be cut (dashed), by a springy
    solid, and by any material of a scene that has a plate.],
) <fig-particle-fields>

#figure(
  align(left, {
    set par(justify: false)
    table(
      columns: (26mm, 1fr, 25mm),
      align: (left, left, left),
      table.hline(stroke: 0.6pt),
      table.header([*Material*], [*Extra arrays*], [*Count rule*]),
      table.hline(stroke: 0.4pt),
      [one liquid], [none], [may be split and merged],
      [mixture of N liquids that mix], [`ingredient_fractions` (N doubles)], [may be split and merged],
      [snow], [`springy_deformation`, `permanent_volume_change`; `plate_side` if it can be cut], [keeps its count],
      [springy solid], [`springy_deformation` (the whole deformation: nothing is permanent), `plate_side`], [keeps its
        count],
      [gas markers], [none], [may be split and merged],
      [any material in a scene with a plate], [`plate_side`], [unchanged],
      table.hline(stroke: 0.6pt),
    )
  }),
  caption: [The extra arrays of each material and its count rule. A material with the count rule "may be split and
    merged" (`CountRule::kMayBeSplitAndMerged`) also carries `merge_wait_passes`.],
) <tab-particle-fields>

Two choices keep the arrays small. Liquids that do not mix are two materials, so a particle needs no "phase" number:
which liquids mix is which ingredients share a material. An ingredient id is not stored per particle either, because
the material's list of ingredients fixes their order. And a particle stores the fraction of each ingredient, not its
amount. The amount of ingredient $k$ in a particle is
`ingredient_fractions[k]` × `volume_ratio` × `rest_volume`, in m³. The current volume then has one owner,
`volume_ratio` × `rest_volume`, and the fractions add up to 1. The `volume_ratio` is the current volume divided by the
`rest_volume`, the volume of the particle's material at rest, so it is 1 at rest. The fitted change of the velocity
around the particle, `fitted_velocity_change`, is the one Jiang et al. [1] call the affine matrix; snow keeps its
deformation and its permanent volume change as Stomakhin et al. [19] do; and `plate_side` tells which side of a plate
a particle started on, so that a cut can keep the two sides apart, as in Hu et al. [3].

*Flags.* The array `flags` holds one byte per particle with two bits. `kCarriesFittedChange` (1) says that the particle
carries a fitted velocity change, and `kHasOwnMotion` (2) says that it has a motion of its own to keep, the velocity
it had beyond what the grid gave it. A particle that was just added has no motion of its own yet, so `AddParticles`
leaves `kHasOwnMotion` off.

*Memory.* All real values are doubles, and the memory of a run counts each array at the largest number of particles
the run
allows, `max_particle_count` (@tab-particle-memory). An array that a try can change has two buffers, one of them
committed (@sec-particle-try), so it counts twice. The entries are the ones `BuildParticlesMemoryEstimate` returns,
and `BuildParticles` allocates from the same list, so the table and the allocation cannot drift. A line that counts
per cell block or per added particle is not part of the bytes per particle.

#figure(
  align(left, {
    set par(justify: false)
    table(
      columns: (40mm, 17mm, 12mm, 11mm, 1fr),
      align: (left, left, right, right, left),
      table.hline(stroke: 0.6pt),
      table.header([*Entry*], [*Counted per*], [*Bytes each*], [*Copies*], [*Who has it*]),
      table.hline(stroke: 0.4pt),
      [`id`], [particle], [8], [2], [all],
      [`position`], [particle], [24], [2], [all],
      [`position_when_grouped`], [particle], [24], [2], [all],
      [`velocity.for_next_step`], [particle], [24], [2], [all],
      [`fitted_velocity_change`], [particle], [72], [2], [all],
      [`mass`], [particle], [8], [2], [all],
      [`rest_volume`], [particle], [8], [2], [all],
      [`volume_ratio`], [particle], [8], [2], [all],
      [`flags`], [particle], [1], [2], [all],
      [`size_level`], [particle], [1], [2], [all],
      [`merge_wait_passes`], [particle], [1], [2], [may be split and merged],
      [`ingredient_fractions`], [particle], [8 N], [2], [mixtures],
      [`springy_deformation`], [particle], [72], [2], [snow, springy solid],
      [`permanent_volume_change`], [particle], [8], [2], [snow],
      [`plate_side`], [particle], [8], [2], [when carried],
      table.hline(stroke: 0.4pt),
      [`velocity.for_this_step`], [particle], [24], [1], [all, inside a try],
      [removal marks], [particle], [1], [1], [all, inside a try],
      [grouping keys], [particle or added particle], [8], [1], [all],
      [two orders of the grouping], [particle or added particle], [4 + 4], [1], [all],
      [regroup working array], [particle], [8], [1], [all],
      table.hline(stroke: 0.4pt),
      [waiting list], [added particle], [155 (one liquid)], [1], [all],
      [`group_begin`], [cell block, and one more], [8], [2], [all],
      [`cell_begin`], [cell block], [256], [2], [all],
      [written marks], [cell block], [2], [1], [all, inside a try],
      [count rule counts], [particle], [4], [1], [may be split and merged],
      [count rule counts], [cell place], [4], [1], [may be split and merged],
      table.hline(stroke: 0.6pt),
    )
  }),
  caption: [The memory entries of the particles of one material. "Copies" is 2 for an array with a committed buffer and
    a try buffer. The first block of lines is counted per particle at `max_particle_count`, the second block is the
    working space of a try and of the grouping, and the last block is counted per cell block, or per added particle
    (`max_added_per_try`) for the waiting list, or, for the count rule counts, per particle and per cell place. The
    waiting list holds one buffer of every carried array except `position_when_grouped` and `velocity.for_this_step`:
    for one liquid 179 − 24 = 155 bytes each. The two orders are
    counted over `max_particle_count + max_added_per_try` items. `group_begin` has `max_cell_blocks + 1` items,
    `cell_begin` 4 bytes for each of 64 places for each of the `max_cell_blocks`, 256 bytes for a block, and the
    written marks one item for each block. The two "count rule counts" lines are the prefix-sum buffers of the count
    rule on either processor: 4 bytes for each particle (`max_particle_count`) and 4 bytes for each cell place
    (`max_cell_blocks` × 64). Once per run, `Particles` also holds the order buffers and the sum
    buffers of the grouping and the sums, and one entry each for the lowest failing id and the GPU failure.],
) <tab-particle-memory>

The sum of the lines of the first two blocks, copies included, is the memory per particle (@tab-particle-memory-sums).
For one liquid the arrays of every material and `merge_wait_passes` come to 179 bytes in each of two buffers, or 358
bytes. A try adds 24 bytes for `velocity.for_this_step` and 1 byte for the removal mark, and the grouping adds 8 + 4 +
4 + 8 =
24 bytes of keys, orders and working array. So one liquid takes $358 + 25 + 24 = 407$ bytes per particle. A mixture
of $N$ liquids adds $8 N$ bytes in each of two buffers, 16 $N$ more. Snow has no `merge_wait_passes`, and it carries
72 + 8 bytes more in each buffer. The ten common arrays are $8 + 24 + 24 + 24 + 72 + 8 + 8 + 8 + 1 + 1 = 178$ bytes,
so snow has $178 + 80 = 258$ bytes in each of two buffers; with the same 49 bytes of try and grouping space that is
$2 times 258 + 49 = 565$ bytes. A springy solid carries `springy_deformation` and `plate_side`, also 80 bytes more than
the common arrays, and so has the same 565 bytes. Gas markers carry no extra array: 407 bytes before the count rule
counts, 411 with them. A material that may be split and merged adds the 4 + 4 bytes of the count rule counts, 4 for
each particle and 4 for each cell place, so one liquid takes 411 bytes for each particle and also 4 bytes for each
cell place. When some material may be split and merged, `Particles` also holds the count rule's working records once,
four more entries: 200 bytes of status for each such material, 8 bytes of new particles for each cell block and such
material, and two energy partials of 8 bytes for each cell block, so a pass allocates no run memory and no GPU memory.

#figure(
  align(left, {
    set par(justify: false)
    table(
      columns: (auto, auto, auto, auto, auto),
      align: (left, right, right, right, right),
      table.hline(stroke: 0.6pt),
      table.header([*Material*], [*Arrays, one buffer*], [*Both buffers*], [*Try and grouping*], [*Per particle*]),
      table.hline(stroke: 0.4pt),
      [one liquid], [179], [358], [49], [407],
      [mixture of N liquids], [179 + 8 N], [358 + 16 N], [49], [407 + 16 N],
      [snow], [258], [516], [49], [565],
      [snow that can be cut], [266], [532], [49], [581],
      [springy solid with `plate_side`], [258], [516], [49], [565],
      [gas markers], [179], [358], [49], [407],
      table.hline(stroke: 0.6pt),
    )
  }),
  caption: [Bytes per particle at `max_particle_count`, from the entries of @tab-particle-memory. "Try and grouping" is
    24 + 1 for `velocity.for_this_step` and the removal mark, and 8 + 4 + 4 + 8 for the grouping. The waiting list and
    the lines per cell block are not included, and neither are the count rule counts: 4 more bytes per particle
    (and 4 per cell place) for a material that may be split and merged.],
) <tab-particle-memory-sums>

A batched run counts these entries twice: once for the whole particles in CPU memory, at `max_particle_count`, and once
for the loaded particles, at the batch plan's loaded limit (@sec-particle-copies).

== Identity and order <sec-grouping>

A particle's `id` is given once, from the counter `next_particle_id`, and is never used again. Each child of a split
gets a new id, and so does a merged particle. `time` and `state_version` change only when a try is committed;
`grouping_version` changes when the commit carried a regrouping. `next_particle_id` advances inside a try and is
committed or dropped with it.

An index is something else: a position in the arrays of one material, valid for one `grouping_version`. Grouping moves
the particles, so the same particle has another index afterwards, and nothing outside a single stage call may keep an
index. Anything that must survive a regrouping keeps the `id`.

*Grouping.* The transfer needs the particles of one cell together, and a first particle for every cell. So the
particles of a material are kept in groups, one group per cell block, in the order of the grid's blocks. Inside a group
they follow the order of the cell places of the block (the place index of @sec-cell-blocks), and inside a cell place
they follow the id. Wang et al. [5] also group particles by block on the GPU. The order key of a particle is
the pair (the cell place of the active cell that holds it, its `id`). The key is unique, so the order does not depend on
which method makes it.

Two arrays make the groups readable. `group_begin` holds, for each cell block, the index of the first particle of its
group, plus one entry at the end that is the end of the last group; so the group of block $b$ is
`[group_begin[b], group_begin[b + 1])`. `cell_begin` holds, for each of the 64 cell places of each block, the offset
of the first particle of that cell place, counted from the start of its block's group, `group_begin[b]`. Particles of
one cell place are then the run from its `cell_begin` to the next place's, and the last place of a block ends where the
group ends. After grouping, `position_when_grouped`
is set to `position`, so a later check can tell how far a particle has moved since (@fig-grouping).

#figure(
  particle-grouping-figure(),
  placement: auto,
  caption: [Six particles before and after grouping, on the grid of three blocks: block 0 and block 1 are blocks of
    size level 0 cells, block 2 holds the eight size-level-1 cells of one split cell (the cell at $x$ from 4 to
    5). The particles were added in the order of ids 1 to 6; before the grouping a particle has no index, only its place
    in the order of adding. Grouping gives the order block 0 (ids 2, 4, 6), block 1 (id 1), block 2 (ids 3, 5), so every
    particle has another index and none has another id. Inside block 0, ids 2 and 4 share the cell at $x$ from 0 to 1,
    and id 6 is in the next cell.],
) <fig-grouping>

#procedure(
  [`GroupParticlesByBlock`, the arrays of a material in the order of block, cell place and id],
  <proc-group-particles>,
  breakable: true,
  inputs: [the grid's tables; the material's grouped particles, then its waiting particles; the removal mark of every
    grouped particle; the working buffers of the storage.],
  outputs: [every array of the material in the try's buffers, in the new order; `position_when_grouped`; `group_begin`
    and `cell_begin`; the grid version the groups belong to.],
  fails: [the grid has more blocks than `max_cell_blocks` (`kTooManyParticles`, the magnitude is the block count); a
    kept particle is outside the grid (`kOutsideGrid`, the lowest id).],
  ([Check the grid], [A grid with more cell blocks than `max_cell_blocks` fails before anything is read.]),
  ([Make the input], [The input is the grouped particles, then the waiting ones, in that order. A waiting particle
    has no index yet, and an added particle goes after every grouped one.]),
  ([Drop], [A particle that a removal mark says is removed, or replaced by a split or a merge, gets the key
    `UINT64_MAX` before any cell is looked up. It is dropped and is never looked up, so a removed particle that lies
    outside the grid is not an error.]),
  ([Find the cell], [For every other particle, `FindCellAt(tables, position, near)` gives its active cell. No cell
    (`kNoIndex`) is `kOutsideGrid`; the lowest such id over all materials is reported. The key of the particle is the
    `CellPlaceIndex` of the cell.]),
  ([Order], [Two passes of `BuildStableOrder` (@proc-stable-order), with the order buffers of the storage: first by
    `id`, then by the key, with the first order as `previous_order`. The key is the major order and the `id` the
    minor one, because the second pass is stable: equal keys stay in id order, and the dropped
    particles, with the greatest key, come last.]),
  ([Move], [An array whose newest values are committed is gathered into its other buffer in the new order. An array
    already changed in this try (a second grouping in one try) is gathered in place: each 8-byte part of an element
    (the element itself for a byte array) is gathered into a working array of 8 bytes per particle and written back.
    A committed buffer is never written.]),
  ([Mark], [`position_when_grouped` is `position`. `group_begin` and `cell_begin` are filled from the ordered keys.
    The grid version is recorded, and the waiting list is empty.]),
  closing: [After this, the arrays are a permutation of the kept and the waiting particles without the dropped ones.
    Particle $i$ lies in the group of block $b$ exactly when the block of its cell is $b$, and in the run of cell
    place $c$ exactly when its cell place is $c$; ids ascend inside a cell place, not inside a whole block.],
)

`CheckGrouping` returns `kGroupingStale` after any add or remove until grouping runs again, and
`kMovedTooFarSinceGrouped` when any axis of `position − position_when_grouped` is larger than
`max_move_since_grouped`. A particle may leave its cell between two groupings: the groups then stay as they were, and
the order key is the cell of `position_when_grouped`.
The old code's shifted bins and ties in order of arrival are not kept.

== A try and its commit <sec-particle-try>

A step does not write on the committed particles. Every array has two buffers, and for each array one of them holds
the committed values. A try is a set of changes made in the other buffers, and it is either committed or rejected
(@fig-particle-try).

#figure(
  particle-try-figure(),
  placement: auto,
  caption: [The two buffers of three arrays through one try. C marks the buffer that holds the committed values and T
    the buffer of the try. Stage 1 changes `position` for the first time: it reads the committed buffer and writes the
    other. Stage 2 changes `position` again, now in place, and changes `velocity.for_next_step` for the first time.
    At the commit the buffers that hold the try become the committed ones, and `mass`, which no stage changed, keeps
    its buffers.],
) <fig-particle-try>

+ `BuildTry` copies nothing. The try reads the committed buffers.
+ The first `BuildFieldsToChange` that names an array points its `write` at the other buffer and its `read` at the
  committed one. Later changes of that array in the same try read and write the try's buffer, so `read` and `write`
  are the same. This is safe because a stage visits one particle at a time and reads that particle's own values before
  it writes them, so changing in place gives the same bytes. The grouping is not such a stage: it moves particles to
  other indexes, so it gathers through a working array (@proc-group-particles). `velocity.for_this_step` has one
  buffer: it is made and used inside one try.
+ After a failed stage the try's arrays are unspecified, and the try can only be rejected.
+ `CommitTry` checks first that nothing waits and no removal mark is set (`kGroupingStale`), then that each changed
  array was written for all cell blocks, then makes the try's buffers the committed ones (@proc-commit-try).
+ `RejectTry` forgets which buffers were written. Ids, counts, versions and values are as before `BuildTry`.

The invariant is that no write pointer handed out by a try ever points at a committed buffer. The old code copied the
committed particles at the start of every try, and again for a third "frame start" copy; this design copies nothing.

*Written marks.* A stage may change only a range of the cell blocks, so each material keeps one list of the arrays
written in this try for each cell block, the written marks. `BuildFieldsToChange` for a range looks at them. If no block
of the range was written, `read` is the committed buffer and `write` the other. If every block was written, both are the
try's buffer. If only some were written, the committed values of the blocks not yet written are first copied into the
try's buffer, one copy for each run of blocks, and then both are the try's buffer. The range is then marked written.
`velocity.for_this_step` has one buffer, so its `read` is null unless every block of the range was written.
A grouping writes every array in full, so it sets the written marks of every block of its new grouping for every array
the material carries except `velocity.for_this_step`, whose values it drops because they were made for the old order,
and clears the marks of the blocks it does not have. A read of an array that is written for some blocks and not for
others shows the newest value of each block: a read of the try for a range, a grouping and the grouping check first copy
the committed values of the blocks they read that are not yet written into the try's buffer, without marking them, and
then read that buffer. This changes no newest value. `velocity.for_this_step` has no committed values to copy, so its
`read` stays null unless every block was written. Only `CommitTry` needs every block written, and it returns
`kArrayPartlyWritten`, with the first block that lacks a mark, when a changed array lacks one.

Contact meets this rule too. `contact::MoveParticles` accepts a moved position that is the same pointer as its start
position, and a velocity for the next step that is the same pointer as the velocity it reads, which is the try's
buffer; any other overlap is still `kBadInput`. The step passes them so in every step, because `MixParticleVelocity`
writes the velocity that the contact call then reads and writes.

*Removal marks.* A try also has one byte for every grouped particle: 0 for kept, `1 + RemoveReason` for removed, and
255 for replaced by a split or a merge. A replaced particle is not a removal, and it is not in any removed amount.
A mark is set only before the try's grouping, and that grouping drops the marked particles and clears every mark, so a
committed state holds none (@sec-add-remove).

#procedure(
  [`CommitTry`, the try becomes the committed state],
  <proc-commit-try>,
  inputs: [the try, with the written marks of every cell block; `committed_time`, the new `time`.],
  outputs: [the committed buffers of every changed array; `time`; `state_version`; `grouping_version` when the commit
    carried a regrouping.],
  fails: [a particle waits or a removal mark is set (`kGroupingStale`), or a changed array was not written for all cell
    blocks (`kArrayPartlyWritten`); nothing changes and the try is dropped.],
  ([Check grouped], [No particle waits and no removal mark is set; the grouping of this try brought the waiting
    particles in and dropped the removed ones. Otherwise the result is `kGroupingStale`, and the committed state is as
    before.]),
  ([Check], [A changed array must be in the written marks of every cell block. A `ReadParticleGroups` of a range
    counts as a write of its blocks (@sec-particle-copies). A changed array that some cell block lacks is
    `kArrayPartlyWritten`, and the committed state is as before. An array no stage changed is never a failure.]),
  ([Flip], [For every changed array, the try's buffer becomes the committed buffer. An array no stage changed keeps its
    buffers. The written marks are forgotten.]),
  ([Label], [Set `time` to `committed_time`. Add one to `state_version`. If the try carried a grouping, change
  `grouping_version`.
    `next_particle_id` stays as the try left it.]),
  closing: [Nothing is copied: the commit only changes which buffer is the committed one. A rejected try
    (`RejectTry`) forgets the written marks and leaves everything else as it was before `BuildTry`.],
)

== Split one particle into eight <sec-split>

A particle is as wide as the cell it was made for: a particle of size level $l$ stands for a cell of width $H$, the
width of size level $l$, and its `size_level` says so. When a cell is split into eight, the particle in it has to become
eight particles of size level $l + 1$ without losing mass, momentum, angular momentum or kinetic energy. Eight children
that sat at the centres of the eight small cells, at $plus.minus H \/ 4$ on each axis, would keep mass and momentum, but
neither the angular momentum nor the kinetic energy of the fitted change $C$: the spread of the particle's position over
the grid is lost.
The spread of a full set of faces of width $w$ is the diagonal entry $w^2 \/ 4$ of @eq:weighted-spread
(`ComputeCompleteWeightedSpread`), so the parent has the spread $H^2 \/ 4$ and a child, in a cell of width $H \/ 2$, has
only $H^2 \/ 16$. The children's positions must supply the rest, $3 H^2 \/ 16$, on each axis. That fixes the offset
(@eq-split-offset, @fig-split):

$ "spread"(w) = w^2 / 4, \
  "offset" = sqrt("spread"(H) - "spread"(H \/ 2)) \
  = sqrt(H^2 / 4 - H^2 / 16) = sqrt(3) / 4 space H. $ <eq-split-offset>

For a unit cell, $H = 1$ m, the offset is 0.4330127018922193 m, not 0.25 m. Child $k$ of a parent at $bold(x)$ with
velocity $bold(v)$, mass $m$, rest volume $V_"rest"$ and fitted change $C$ lies at
$bold(x)_k = bold(x) + "offset" (plus.minus 1, plus.minus 1, plus.minus 1)$, where bit 0 of $k$ gives the sign of $x$,
bit 1 the sign of $y$ and bit 2 the sign of $z$, and a bit of 0 is the low side. It has

$ bold(v)_k = bold(v) + C (bold(x)_k - bold(x)), \
  m_k = m / 8, quad V_("rest",k) = V_"rest" / 8. $

The `volume_ratio`, the fitted change, `flags`, `ingredient_fractions` and `plate_side` are copied, `size_level` grows
by one, and the eight new ids are consecutive, in the order of $k$. A parent whose `kCarriesFittedChange` is off has
$C = 0$, and its children keep the flag off. The eight offsets sum to zero, so the momentum is kept; each ingredient
volume is shared in eight equal parts, so the amounts are kept; and the kinetic energy including the fitted part,
$ E(p) = m_p / 2 (|bold(v)_p|^2 + "spread"(w_p) |C_p|_F^2), $ with $w_p$ the width of the size level of $p$, is kept,
because the offsets supply exactly the spread the children's cells lack, $"offset"^2 = "spread"(H) - "spread"(H \/ 2)$.
Jiang et al. [1] define the fitted change, and Ding et al. [2] use it on a staggered grid.

*A split is never stopped by what surrounds the particle.* The algebra above holds whatever faces are near the children.
Beside a solid or a size change, the faces near a child are not all there at one size, and the next transfer does not
represent the children's spread exactly; the step sees that as `size_change_kinetic_energy`. No check of whether
the faces around a split are complete runs: nothing would be stopped by its answer, so it is not computed. A split must
not be stopped, for two reasons. A particle moves up to half a cell in one step, so a size change can lie between it and
the surface; a large particle carried up to the surface would otherwise stay large there. And small particles carried
into coarse cells would pile up beyond eight in one cell.

#figure(
  particle-split-figure(),
  placement: auto,
  caption: [A split. Left: a parent at the centre of its cell of width $H$ and its children, four drawn, the other four
    behind them in $z$. Each child sits $sqrt(3) \/ 4 space H$ from the parent along each axis (orange, the corners of
    the dashed square; the arrow is that length along $x$), not $H \/ 4$ along each axis (grey, the dotted square). The
    lengths are per axis, not a distance. They follow from the spreads: the spread of a child's cell, $(H \/ 4)^2$, plus
    the offset squared gives the parent's spread, $(H \/ 2)^2$. Right: a parent of size level 0 that drifted into cells
    of size level 1 is split where it stands, and each child lands in whatever cell is there; the children of size level
    1 in the wide cell are handled by the next pass.],
) <fig-split>

#procedure(
  [The split of one particle into eight, or into $8^k$ (inside `AdjustParticleCount`)],
  <proc-split-particle>,
  breakable: true,
  inputs: [a parent: position, velocity, mass, rest volume, fitted change, `flags`, `size_level`, and the other copied
    values; the size level $c$ of its active cell; the first of the new ids.],
  outputs: [the children, in descendant order, with consecutive ids; the parent is marked replaced.],
  fails: [none of its own: a parent below the size level of its cell has a cell of width at most $H \/ 2$.],
  ([Width], [$H$ is the width of the parent's `size_level`. The offset of the first generation is
  $sqrt(3) \/ 4 space H$.]),
  ([Fitted change], [$C$ is the parent's fitted change, or zero when `kCarriesFittedChange` is off.]),
  ([Children], [For $k$ from 0 to 7, the child lies at $bold(x) + "offset" (s_x, s_y, s_z)$ with bit 0 of $k$ for the
    sign of $x$, bit 1 for $y$ and bit 2 for $z$, moves with $bold(v) + C (bold(x)_k - bold(x))$, and has mass and rest
    volume divided by 8.]),
  ([Copy], [`volume_ratio`, the fitted change, `flags`, `ingredient_fractions` and `plate_side` are copied.
    `size_level` is one more and `merge_wait_passes` is 0.]),
  ([Ids], [The eight children get consecutive new ids in the order of $k$; the parent keeps its id and is marked
    replaced (255), so grouping drops it.]),
  ([Next to the surface], [When $c$ is the smallest size level of the frame, `size_level_count - 1`, the split goes on
    until the descendants match: $k = c$ minus the parent's `size_level` generations, at most `size_level_count - 1`.
    The $8^k$ descendants are computed in one go, none of the middle generations is written: generation $g$ has width
    $H \/ 2^g$ and offset $sqrt(3) \/ 4 space H \/ 2^g$, a descendant lies at $bold(x)$ plus the sum of the offsets of
    its generations, moves with $bold(v) + C$ times its distance from $bold(x)$, has mass and rest volume divided by
    $8^k$, and has `size_level` $c$. They are in descendant order, the child index of the first generation most
    significant, and get $8^k$ consecutive ids. In any other cell one generation is made per pass.]),
  closing: [Nothing stops a split: the faces around a child are not looked at. Mass, rest volume, momentum, angular
    momentum and $E$ are kept by the algebra of @eq-split-offset.],
)

== Merge two to eight into one <sec-merge>

The merge is the split run backwards, with one new difficulty: eight particles can be anywhere in their cell, not at the
corners of the split. Take $n$ particles of one material, one `plate_side`, one `flags` value and one size level, all in
one active cell, in order of id. Let $h$ be the width of their size level; the merged particle has width $2 h$. Every
sum is taken in that order, and positions and velocities are taken relative to the first particle before they are
weighted, so that a position far from the origin does not eat the digits. With masses $m_c$, positions $bold(x)_c$,
velocities $bold(v)_c$ and fitted changes $C_c$,

$ M = sum_c m_c, quad w_c = m_c / M, \
  bold(x)_"merged" = sum_c w_c bold(x)_c, quad bold(v)_"mean" = sum_c w_c bold(v)_c, $

and with $bold(r)_c = bold(x)_c - bold(x)_"merged"$, the position spread of the particles, in widths $h$, is the
$3 times 3$ matrix $S = sum_c w_c bold(r)_c bold(r)_c^T \/ h^2$, which has no unit. The merged particle has the mass and
the rest volume $V_"rest"^* = sum_c V_("rest",c)$ of the sum, the position $bold(x)_"merged"$ and the velocity
$bold(v)_"mean"$, so momentum is kept. Its `volume_ratio` is the average of the `volume_ratio`s weighted by rest volume,
and each ingredient fraction is the average weighted by current volume, so the volume of every ingredient is kept. Its
fitted change is chosen so that angular momentum is kept, including the fitted part:

$ C^* = (sum_c m_c (bold(v)_c - bold(v)_"mean") bold(r)_c^T) / (M "spread"(2 h)) \
  + "spread"(h) / "spread"(2 h) sum_c w_c C_c. $ <eq-merge-fit>

The first term is the angular momentum that the particles' velocities carry around their centre, handed to $C^*$; the
second is the fitted part of each child, scaled by the ratio of the spreads. A child with `kCarriesFittedChange` off
contributes $C_c = 0$.

*The merge gap.* The merged particle stands for a cell of width $2 h$, so its spread is $"spread"(2 h) = h^2$, and each
child has its own $"spread"(h) = h^2 \/ 4$. The two add up to the spread of the merged cell only if the children's
position spread $h^2 S$ fits in the difference. The room in widths $h$ is $(h^2 - h^2 \/ 4) \/ h^2 = 3 \/ 4$ on each
axis, and what is left of it, in the worst direction, is bounded by the row-sum bound on the symmetric matrix $S$ (the
sum of the absolute entries of the row bounds the largest eigenvalue of $S$):

$ "gap" = ("spread"(2 h) - "spread"(h)) / h^2 \
  - max_a (S_(a a) + sum_(b != a) |S_(a b)|) \
  = 3 / 4 - max_a (S_(a a) + sum_(b != a) |S_(a b)|). $ <eq-merge-gap>

A merge is done only when $"gap" > 10^(-9)$ (`kMergeGapFloor`), which is far above the rounding of the outer products
and sums that form the gap. A chunk whose gap is not above the floor is not merged and is tried again at the next pass
(@fig-merge). With a positive gap the kinetic energy lost, $sum_c E(c) - E("merged")$, is zero or more. Eight children
fresh from a split have gap exactly zero, because their position spread is the very room, so they are not merged back
until they have moved closer. Mass, rest volume, current volume, each ingredient volume, momentum and angular momentum
including the fitted part are kept; the kinetic energy is not, and its loss is returned. The merged particle gets a new
id, `size_level` one smaller and the common `flags`.

*A worked case.* Two particles of 1 kg at $x = plus.minus 0.25$ m, with $h = 1$ m, the one at $+0.25$ m moving at $+1$
m/s along $x$ and the other at $-0.25$ m at $-1$ m/s, have $S_(x x) = 0.0625$, so the gap is $0.75 - 0.0625 = 0.6875$.
Then $bold(v)_"mean" = 0$ and $C^*_(x x) = (1 dot 1 dot 0.25 + 1 dot (-1) dot (-0.25)) \/ (2 dot 1) = 0.25$ 1/s. The
particles had $1$ J together (their fitted changes are zero); the merged particle has
$(2 \/ 2) (0 + 1 dot 0.25^2) = 0.0625$ J, so 0.9375 J are lost. The lost energy is the part of the particles' motion
that a single mean velocity and one $C^*$ cannot hold.

#figure(
  particle-merge-figure(),
  placement: auto,
  caption: [The merge gap in a slice of one active cell; $h$ is the width of the particles' size level and $2 h$ that of
    the merged particle. The dot in the middle is the merged position, the ellipse is one standard deviation of the
    particles' position spread, and the dashed circle has the radius $sqrt(3 \/ 4) space h$ that the room of 3/4 allows.
    Left: the spread is inside and the chunk is merged. Right: it is outside, the gap is not positive and the chunk is
    left for the next pass. The test itself is the row sum of @eq-merge-gap, which is a little stricter than the
    ellipse.],
) <fig-merge>

#procedure(
  [The merge of two to eight particles into one (inside `AdjustParticleCount`)],
  <proc-merge-particles>,
  breakable: true,
  inputs: [$n$ from 2 to 8 particles of one material, `plate_side`, `flags` and `size_level`, in one cell, sorted by id;
    the width $h$ of their size level; a new id.],
  outputs: [one particle of `size_level` one smaller, or nothing written when the gap test stops it; the kinetic
    energy lost.],
  fails: [none of its own: a gap not above the floor leaves the chunk as it was and is counted.],
  ([Relative to the first], [Positions and velocities are taken relative to the first particle, in the order of id.]),
  ([Sums], [$M$, the weights $w_c$, $bold(x)_"merged"$ and $bold(v)_"mean"$ in that order; the sums of the relative
    values give them relative to the first particle, so add the first particle's position and velocity back to get
    $bold(x)_"merged"$ and $bold(v)_"mean"$. Rest volume, the weights of
    `volume_ratio` and of the fractions are summed in the same order.]),
  ([Spread], [$S$, the sum of $w_c bold(r)_c bold(r)_c^T$ divided by $h^2$.]),
  ([Gap], [`gap` of @eq-merge-gap. If it is not above $10^(-9)$ the chunk is not merged: add one to
    `skipped_too_spread_count`, change nothing else, stop.]),
  ([Fit], [$C^*$ of @eq-merge-fit; $C_c$ is zero for a particle with `kCarriesFittedChange` off.]),
  ([Amounts], [`rest_volume` is the sum; `volume_ratio` is the sum of `volume_ratio` times `rest_volume`, divided by the
    rest volume; each fraction is the sum of fraction times `volume_ratio` times `rest_volume`, divided by the sum of
    `volume_ratio` times `rest_volume`.]),
  ([Write], [New id, `size_level` one smaller, `flags` and `plate_side` common to the chunk, `merge_wait_passes` 0; the
    $n$ particles are marked replaced.]),
  ([Energy], [The kinetic energy lost is the sum of $E(c)$ minus $E("merged")$, with the width of the size level of
    each particle.]),
  closing: [With a positive gap the energy lost is zero or more.],
)

== Keeping the count right <sec-adjust-count>

*Particle size follows the cell.* Every liquid cell holds about eight particles of its own size: a particle's
`size_level` is its cell's size level, and its rest volume is one eighth of its cell, $(w \/ 2)^3$ for a cell of width
$w$. A cell $k$ size levels coarser than the smallest holds eight particles each of $8^k$ times the volume of the
smallest particle. This holds at every depth, and the start state is already so, because the scene's particles are
seeded in each start cell at its own size level. When a resize merges eight cells of size level $l + 1$ into one of size
level $l$, the particles of those cells are merged into particles of size level $l$; when it splits a cell, the
particles of the cell are split. A resize changes a cell by one size level at most, so a cell that coarsens by $k$ size
levels gets its particles merged over $k$ resizes, one size level per resize. Particles that drift across a size change
are split or merged the same way at the next passes. No other code is needed.

`AdjustParticleCount` does this. The cell resize calls it at every resize pass, over all cell blocks, inside the resize
transaction, once the try is grouped for the resized grid. It looks at each material whose count rule is
`kMayBeSplitAndMerged` and at each cell block in order, and it never stops a split or a merge for a reason outside the
particle's own cell.

*Mismatched particles.* A particle is a candidate when its `size_level` differs from the size level of its active cell
on the resized grid; the candidates are counted in `mismatched_particle_count`. Whether `kCarriesFittedChange` is on
does not matter: a candidate with it off is read with $C = 0$, and what it makes keeps the flag off. A particle that is
not a candidate gets `merge_wait_passes` 0.

*Too large.* A candidate whose `size_level` is below the size level $c$ of its cell (a smaller number is a wider
particle) is wider than the cell. Taken in the grouped order, cell place and then id, it is split
(@proc-split-particle). Where $c$ is the smallest size level of the frame, `size_level_count - 1`, the particle is split
again and again, $c$ minus its `size_level` generations in this one pass, so that no too-large particle reaches the next
transfer next to the surface. In another cell it is split one generation per pass, and a child in a cell of another size
level is a candidate of the next pass. A descendant that lands inside a solid is handled by the next `MoveParticles`
like any particle that starts inside (`started_inside_count`).

*Too small.* A candidate whose `size_level` is above $c$ (a larger number is a narrower particle) is narrower than the
cell and is a merge candidate. For each active cell, in cell place order, the candidates form classes by material,
`plate_side`, `flags` and `size_level`; the classes follow the id of their first member, and each class is taken in
ascending id. This is the stable order, so that the CPU, the GPU and any cut of the blocks into ranges cut the same
chunks, because every member of a chunk lies in one cell and so in one block. A class is cut into chunks of eight in
that order, the remainder last (@tab-chunk-outcomes).

#figure(
  align(left, table(
    columns: (auto, 1fr),
    align: (left, left),
    table.hline(stroke: 0.6pt),
    table.header([*Chunk*], [*`merge_wait_passes` and result*]),
    table.hline(stroke: 0.4pt),
    [eight particles], [unchanged; merged at once],
    [two to seven], [each member's count grows by one (at most 255); merged if the first member's count is at least 16,
      else the chunk waits (`waiting_particle_count`)],
    [one particle], [its count grows likewise; it stays a valid particle (`lone_particle_count`)],
    [gap not above the floor], [the counts after this pass's increase; not merged, `skipped_too_spread_count` grows,
      tried again],
    table.hline(stroke: 0.6pt),
  )),
  caption: [What a chunk of a class does at a pass. A merged particle has `merge_wait_passes` 0 and `size_level` one
    smaller; if that still differs from $c$ it is a candidate of the next pass.],
) <tab-chunk-outcomes>

A chunk of eight is merged at once. For a remainder of two to seven the count of each member grows first, and the chunk
is merged when its first particle then has `merge_wait_passes` of at least `kMaxMergeWaitPasses`, 16; so a group that
appears at pass 1 is merged at pass 16, not at pass 15. A remainder of one cannot merge: its count grows likewise, and
it stays as a valid particle counted in `lone_particle_count`. If a later pass gives it company, its old count carries
over, but a chunk reads only the count of its first particle (the lowest id): when that is the lone particle, the chunk
merges as soon as the count, grown by one at that pass, reaches 16, which can be at once; when another particle is
first, that particle's count decides. The only thing that stops a merge is the gap test: a chunk that fails it adds one
to `skipped_too_spread_count`, its members count as waiting with the counts they have after this pass's increase (a
chunk of eight had none), and it is tried again at the next pass. A merged particle follows @eq-merge-fit and
@eq-merge-gap and the field rules of the merge section; a split copies every field except mass, rest volume, position,
velocity, `size_level`, id and `merge_wait_passes`. Only liquid and gas markers have this count rule: they carry no
per-particle material state beyond `volume_ratio` and the fractions. Snow and springy solids keep their count
(`kKeepsItsCount`) and are never split or merged.

*Ids and the count.* The ids of a pass go block by block in order. Inside a block, first the descendants of each split
particle in grouped order, $8^k$ consecutive ids per parent in descendant order, then the merged particles in cell place
order, chunks in order. The places in the waiting list come from integer prefix sums of per-block counts, so a pass that
would exceed `max_added_per_try` or the particle limit writes nothing and fails with `kTooManyParticles`. A split child
may land in a neighbouring block; it waits in the try and the next grouping places it. All the particles of a merge are
in one cell, so a block never needs another block's particles. `merge_wait_passes` costs one byte per particle in each
of its two buffers (@tab-particle-memory).

*What is reported.* Per block, the change of $E$ over its splits in grouped order and then over its merges in chunk
order is summed, and the block sums are added by the tree sum in block order (@sec-fixed-order-sums): that is
`kinetic_energy_change`. It is zero up to rounding for splits, because the offset supplies the spread, and zero or
less for merges with a positive gap, where it is minus the energy the merges lost. Mass and rest volume are exact up to
the fixed-order sums, and momentum is exact. The integer counts are sums of per-block values.

*On the GPU.* The pass is a chain of launches, each with one item for each particle, cell place or block, and no item
reads what another item of its launch writes. The GPU runs each launch as one thread for each item; the CPU runs the
same functions in a loop over the items, so both processors count, decide, write and add up with one coding, and the
counts, the ids, the snapshot bytes and the two energies are the same bits on both. One item for each particle counts
the descendants it makes (0 unless it is too large) and one item for each active cell cuts the cell's too small
particles into chunks and counts the chunks that merge; the cell's item makes the chunks alone, whatever the number of
particles of the cell and whichever thread blocks they fall into. The items add their tallies to a status record with
integer additions, one counter for each number of generations of a split, so that the host forms the number of
descendants exactly as a loop over the parents would. The host reads the record, makes the checks in the same order
(marks, then room, then ids), and turns each of the two arrays of counts into places with an exclusive prefix sum of
integers (@sec-stable-order). A pass whose new particles of a material do not fit its room fails with
`kTooManyParticles`. The waiting-list check also holds the new particles of a material
below $2^(32) - 1$, the width of the counts and places, because `BuildParticles` bounds
`max_particle_count + max_added_per_try` by $2^(32) - 1$. An item's place in the waiting list is
its sum plus the merged particles of the earlier blocks (for a parent) or the descendants of the blocks up to its own
(for a merge), and its id is the same count from the ids given before its block, which one thread sums over the new
particles of every block and material in order. Then the same items write their own places, their own removal marks and
their own `merge_wait_passes`. The energies are one partial for each block, made by one item for each block in grouped
order and summed by the tree sum on the CPU, so the places, the ids, the counts and the energies are the same on both
processors. Every working array of the pass is one of the memory entries of @tab-particle-memory, so a pass allocates
no run memory and no GPU memory. The thread that decides a chunk keeps its eight particles and the merge made from
them as locals, more than the driver's default stack of 1,024 bytes, so the memory plan of a run that uses the GPU
adds the entry "particles: GPU stack of the count rule" (`BuildCountRuleStackEstimate`), counted once for the largest
stack of its modules, and `BuildParticles` raises the stack when it builds the particles.

*The bound.* A group of two or more particles of one class persists at most 16 passes after it last gained a member,
unless the gap test stops it; at most one lone particle per cell, material, side, `flags` and size level
persists, with no time bound. Both are reported, as `waiting_particle_count` and `lone_particle_count`; the step's
`StepReport::mismatched_particle_count` counts the candidates. Ferstl et al. [17] also keep particles only where the
surface needs them and refill; here the size of a particle follows its cell instead.

#procedure(
  [`AdjustParticleCount`, split and merge particles to the size of their cell],
  <proc-adjust-particle-count>,
  breakable: true,
  inputs: [the grouped try of the resized grid; the cell blocks of a range; each material's count rule.],
  outputs: [new particles in the waiting list, the replaced particles marked, `merge_wait_passes` of every particle, and
    `mismatched_particle_count`, `waiting_particle_count`, `lone_particle_count`, `skipped_too_spread_count` and
    `kinetic_energy_change`.],
  fails: [more particles than `max_added_per_try` or the particle limit (`kTooManyParticles`, nothing written).],
  ([Materials and blocks], [For each material with `kMayBeSplitAndMerged`, for each cell block in order: steps 2 to 8.
    Step 9 follows once the counts of every block are known, and step 10 comes last.]),
  ([Candidates], [A particle is a candidate when its `size_level` differs from the size level $c$ of its active cell on
    the resized grid. Count them. Every particle that is not a candidate gets `merge_wait_passes` 0.]),
  ([Too large], [For a candidate with `size_level` below $c$ (a wider particle), in grouped order, split it by
    @proc-split-particle. If $c$ is the smallest size level of the frame, `size_level_count - 1`, split it until its
    descendants have `size_level` $c$, all in this pass; else one generation. Nothing stops it.]),
  ([Classes], [For the candidates with `size_level` above $c$ (a narrower particle), per active cell in cell place
    order: classes by material, `plate_side`, `flags` and `size_level`, in order of the first member's id; in each
    class, ascending id. Cut each class into chunks of eight in that order, the remainder last.]),
  ([Chunk of eight], [Merge it by @proc-merge-particles at once.]),
  ([Remainder of two to seven], [Add one to the `merge_wait_passes` of every member, saturating at 255. If the chunk's
    first particle now has `merge_wait_passes` of at least 16, merge the chunk; else it waits, and
    `waiting_particle_count` grows.]),
  ([Remainder of one], [Add one to its `merge_wait_passes` likewise. It stays and `lone_particle_count` grows.]),
  ([Gap], [If the merge of step 5 or 6 finds a gap not above `kMergeGapFloor`, the chunk is not merged,
    `skipped_too_spread_count` grows by one, its members count as waiting with the counts they have after the increase
    of step 6 (a chunk of eight had none), and it is tried at the next pass.]),
  ([Ids], [Once the counts of every block are known, give the ids by block: first the split descendants
    of each split particle in grouped order, then the merged particles in cell place order. The places in the waiting
    list come from prefix sums of per-block counts. If the limit would be passed, write nothing and fail with
    `kTooManyParticles`.]),
  ([Report], [Last, sum $E$(after) minus $E$(before) over the splits and then the merges of each block, add the
    block sums by the tree sum in block order, and add the integer counts of the blocks.]),
  closing: [A merged particle with a `size_level` that still differs from $c$, and a child of a split in a cell of
    another size level, are candidates of the next pass.],
)

== Adding and removing <sec-add-remove>

`AddParticles` checks the values (finite, positive mass and volumes, fractions that sum to 1), gives ids in the input
order, and appends the particles to the try's waiting list: one per material, with room for `max_added_per_try`
particles of every array the material carries except `position_when_grouped` and `velocity.for_this_step`. Ids come
from one `next_particle_id` for all materials and start at 1. Both reasons, `kFromSource` and `kRefillRegion`, start
with `kHasOwnMotion` off. The reason only labels the amounts the call returns: `kFromSource` is new material, and
`kRefillRegion` is material that was already counted on the grid, such as the gas markers `gas::FindMarkerChanges`
adds. A waiting particle has no index; the next grouping puts it in its place.

`ComputeRefillParticle` gives the particles of one cell. For $n$ particles in a cell of width $h$, particle 0 is at the
centre when $n$ is odd. The others go in pairs to opposite `cell_eighth` centres, at $plus.minus h \/ 4$ on each axis,
lowest eighth first, with $x$ as bit 0. With the cell's density $rho$ and current volume $V$, and the volume ratio $r$
of the cell, a particle has
$ m = rho V / n, quad V_"rest" = V / (n r), quad bold(v) = bold(v)_"cell" + C bold(o), $
where $C$ is the fitted velocity change and $bold(o)$ the particle's offset from the cell centre. With $n = 8$, the
seeding and refill count, the eight particles sit at the centres of the cell eighths in the order 0, 7, 1, 6, 2, 5, 3,
4, and for a volume ratio of 1 and a current volume of $w^3$ each has a `rest_volume` of $(w \/ 2)^3$. Ferstl et al.
[17] keep particles only near the surface and also refill them.

`RemoveParticles` marks particles by index with their `RemoveReason`; the removal mark of each is set in the try. The
call returns their amounts so that the caller's ledger can say where the material went. `kMarkerNotNeeded` labels a gas
marker that the upkeep of the gas removes, because a cell has too many or no longer holds gas; like every reason it
changes nothing but the label.

A try adds and removes only before it groups (@fig-particle-add-remove-order). The marked particles stay readable
until the grouping of the same try drops them, and that grouping also brings the waiting particles in, so a committed
state holds no waiting particle, no removed particle and no removal mark. `CheckGrouping` returns `kGroupingStale`
after any add or remove until `GroupParticlesByBlock` runs (@proc-group-particles), and `CommitTry` returns the same
status for a try in that state (@proc-commit-try). A particle that leaves the domain through an open side in stage 16
is the one case not removed in the step where it leaves: it is committed where it ended, beyond that side, and the
next step removes it in its stage 1, beside the outlet and gas-marker removals, before its stage 2 grouping.

#figure(
  particle-add-remove-order-figure(),
  caption: [Two consecutive steps. Stage 1 adds and removes, stage 2 groups: the waiting particles come in and the
    removed ones are dropped. Removal marks may exist only from stage 1 to stage 2. In stage 16 a particle ends beyond
    the open top side; the commit in stage 20 holds it, and the next step removes it in its stage 1 and drops it in its
    stage 2.],
) <fig-particle-add-remove-order>

== Checking values and summing amounts <sec-particle-checks>

*Checking.* `CheckParticles` reads the newest values of a range of cell blocks, for the committed particles or for a
try, and fails with `kBadInput` at the first rule a particle breaks. The rules, in this order: position, position when
grouped and the velocity for the next step are finite, and so is the velocity for this step when the read has it (inside
a try whose range wrote it); the fitted velocity change is finite when the particle's `kCarriesFittedChange` flag is
set, since it is ignored otherwise; mass, rest volume and volume ratio are finite and above 0; the size level is below
`kMaxSizeLevels`; the ingredient fractions are finite, at least 0, and sum to 1 within `kFractionSumTolerance` (1e-12);
the springy deformation and the permanent volume change are finite when the material carries them. A last rule concerns
the order: inside one cell place the ids ascend. The work is one item for each cell place of the range, so on the GPU
one thread. Of all the particles that fail, in all materials, the failure names the one with the lowest id, whatever the
order of the threads or of the materials (ids are unique across the materials): the GPU offers each failing id to one
64-bit entry with an integer minimum (no floating-point atomic), and then the thread that holds that id writes its
failure into a one-entry record, which the CPU reads back. The magnitude is the offending value: a NaN for a value that
is not a number, the sum for fractions that do not sum to 1, the earlier id for an id out of order. Each material is
checked on its own, and the check keeps the lowest id over them all.

*Summing.* `ComputeAmounts` adds the mass, the rest volume, the current volume (`volume_ratio * rest_volume`) and the
momentum (`mass * velocity.for_next_step` on each axis) in two steps. For each cell block, one partial: a running sum
over the block's particles in grouped order. Then the tree sum of @sec-fixed-order-sums over the partials in block
order, once for each amount. The partials are made by one thread for each block on the GPU, into memory that the call
holds and frees; the tree sum runs on the CPU for both processors, so the two give the same bits unless a value is NaN.
`ComputeAmountsPerBlock` gives the partials, so that a caller that sees the grid in several ranges can tree-sum over the
whole grid and get the bytes that one range over the whole grid gives. A running sum over all particles would not:
four blocks of one particle each, with the masses 1e16, 1, −1e16 and 1 kg, sum to 0 by the tree and to 1 by a running
sum.

== Snapshots and loaded groups <sec-particle-copies>

*Snapshots.* A full snapshot, the saved state, holds every carried array and `position_when_grouped`. The committed
order is the grouping of `position_when_grouped`, not of `position`: between two groupings a particle may have moved
into another cell. `BuildParticlesFromSnapshot` therefore finds the cell place of each `position_when_grouped` on the
given grid, checks that the stored order is (that cell place, id), and returns `kGroupingStale` otherwise. It rebuilds
`group_begin` and `cell_begin` from the stored order and reorders no array, so a continued run adds in the order of
the uninterrupted one. A full snapshot carries `merge_wait_passes` too, so that a continued run merges at the same
pass. `velocity.for_this_step` is never stored, since it is made inside a try. An output snapshot, for playback and
render output, carries `position`, `velocity.for_next_step`, `volume_ratio`, and the arrays no stage changes: `id`,
`rest_volume`, `size_level` and `ingredient_fractions`. An array the material does not carry is empty in both forms,
and asking for it is not an error.

*Loaded groups.* In a batched run the whole try lives in CPU memory, and the stages run unchanged on a loaded try on the
GPU. A loaded try is built over a grid piece: a range of blocks and its border blocks, in the grid's fixed order.

+ `WriteParticleGroups` copies, block by block of the piece, the whole try's group of the matching whole-grid block,
  every carried array. For a piece on the GPU it first reads the block origin of each loaded block,
  `block_in_whole_grid`, back once (4 bytes per block). Inside a block the order is the whole try's order, so
  `cell_begin`, which counts from the start of its block's group, is copied unchanged and `group_begin` is the running
  sum of the block counts. Particle $i$ of loaded block $b$ is particle
  `group_begin_whole[block_in_whole_grid[b]]` + ($i$ − `group_begin_loaded[b]`) of the whole try.
+ Stages change the loaded try through `BuildFieldsToChange` as in a run of one piece. A loaded try never removes:
  `RemoveParticles` on it is `kBadInput`. No stage adds particles to a loaded try or regroups it; the stages that add,
  choose the active cells and resize the cells run on the whole state on the CPU. `ReadParticleGroups` returns
  `kGroupingStale` for a loaded try that was added to or regrouped.
+ `ReadParticleGroups` copies the named arrays of the range's blocks back into the whole try's write buffers (the first
  copy of an array points it at the try's buffer), and records the blocks as written. It carries no removal mark,
  since a loaded try never removes. Border blocks are not copied back: the batch that owns them computes the same
  bytes.
+ Every per-particle value depends only on the particle and its neighbourhood, and every sum of this module is per
  block and then a tree sum over the blocks (@sec-fixed-order-sums). So the operations of this module give identical
  bytes
  for any cut of the ranges, given the same inputs. A batched step as a whole agrees with a step of one piece within the
  tolerance of the solver, not byte for byte, and it gives identical bytes for every cut of one mode.

= Moving velocity between particles and grid <sec-transfer>

Particles carry the material; the grid is where forces, viscosity and pressure are computed. The transfer moves
velocity information between the two. `ParticlesToGrid` gives every grid face a mass, a momentum and, for solids, an
internal force, all summed from the particles near the face. `GridToParticles` gives every particle the grid velocity
at its position, once before the forces and once after the pressure, and two descriptions of how that velocity varies
around the particle. `MixParticleVelocity` then decides how much of the particle's own motion survives into the next
step. The section follows that order, after the weights they all share. The transfer owns the face sums and their fixed
order, the two grid snapshots and their filled faces, the weight rule for faces across a plate, the fitted and the exact
change of velocity, the mixing formula, and the report of every particle that had to follow the grid only. It does not
own the weight curve or which faces are near a particle (@sec-grid), particle storage, ids and grouping
(@sec-particles), solid shapes and the contact response (@sec-contact), or forces, viscosity and pressure.
`MoveParticles` belongs to the step: it needs the contact, the material update, the reactions on free solids, the
distance to the liquid surface and the travel-distance reject, and placed here it would make the transfer depend on four
later modules. The transfer hands the step shared formulas, `MixParticleVelocity` and the grid velocity at a particle,
so the step may fuse them into one GPU function.

== Weights that stay on one side of a plate <sec-same-side-weights>

A particle on one side of a thin plate must not exchange momentum with faces on the other side, or the two sides of the
plate would push each other (Hu et al. [3]). A face is `same_side` for a particle when it is outside every solid
(`outside_solid`) and its own plate side equals the particle's. A scene with no plate has no plate sides: a null
`plate_side` array reads as the pair `{0, kNoPlate}` for every particle, and the faces carry that pair too, so every
face outside a solid is on the same side. The transfer builds the grid's kept mask (`NearbyFaceMask`) from this rule,
one mask per particle and axis, and calls the grid; it does not repeat the grid's arithmetic. Over the kept faces only,
the grid gives (@eq:scaled-weights, @eq:weighted-spread)

$ W = sum_f w_f, quad bold(G) = sum_f bold(g)_f, \
  hat(w)_f = w_f / W, quad nabla hat(w)_f = (bold(g)_f - hat(w)_f bold(G)) / W, \
  bold(m) = sum_f hat(w)_f (bold(x)_f - bold(x)_p), \
  bold(r)_f = bold(x)_f - bold(x)_p - bold(m). $
<eq-same-side-weights>

Here $hat(w)_f$ is `weight`, $nabla hat(w)_f$ is `weight_change` (1/m), and $bold(r)_f$ is `offset_from_mean`, the
centred offset. The weights add up to 1, their changes to 0, and the centred offsets, weighted by the weights, to 0.
Nothing in these formulas assumes 27 faces, faces of one size or weights that add up to 1 before they are scaled, so
one rule serves the complete uniform case (where $W = 1$, $bold(G) = 0$ and $bold(m) = 0$ up to rounding), the sides
of the domain, plates and changes of cell size. A particle with no kept face on some axis, a weight sum $W$ at or
below 0, has nothing to give or to read: that is the error `kNoFaceOnSameSide`.
@fig-same-side-weights shows the kept and the left-out faces of one particle beside a plate.

#figure(
  same-side-weights-figure(),
  placement: auto,
  caption: [The mean offset $bold(m)$ (arrow, drawn 3 times larger) points from the particle toward the kept faces.
    Dot area is the weight $hat(w)_f$; faces across the plate are hollow and left out; Y faces are seen end on.],
) <fig-same-side-weights>

== Particles to the grid <sec-particles-to-grid>

A face $f$ of one axis $k$ receives its mass, momentum, internal force and weight sum from the particles that reach
it on its side. With $m_p$ the particle's `mass`, $V_p$ its `rest_volume`, $v_(p,k)$ the axis-$k$ part of its
`velocity.for_next_step`, $bold(C)_(p,k)$ the three numbers of its `fitted_velocity_change` that belong to axis $k$
(the $k$-th line of the matrix, a vector), and $bold(T)_(p,k)$ the same part of its `internal_force_per_area` (Pa), each
sum runs over the particles of the set whose weight for $f$ is positive and for which $f$ is `same_side`. The face's
`weight_sum`, a field of `GridFromParticles`, is a sum over particles; it is not the particle's weight sum $W$ of
@sec-same-side-weights, which is a sum over faces:

$ "mass"_f = sum_p m_p hat(w)_(p f), \
  "momentum"_f = sum_p m_p hat(w)_(p f) (v_(p,k) + bold(C)_(p,k) dot bold(r)_(p f)), \
  "force"_f = - sum_p V_p (bold(T)_(p,k) dot nabla hat(w)_(p f)), \
  "weight_sum"_f = sum_p hat(w)_(p f). $ <eq-face-sums>

The term with $bold(C)_(p,k)$ is there only for a particle that carries its fitted change (Jiang et al. [1] call that
matrix the affine matrix; Ding, Shinar and Schroeder [2] fit one velocity per staggered axis, which is what the sum
above does). The `force` sum exists only for a material with an internal force: snow, springy solids and cut solids.
Because $sum hat(w) = 1$ and $sum hat(w) bold(r) = 0$, for one axis and one set the faces together hold, in exact
arithmetic, the particles' mass and momentum, $sum_f "mass"_f = sum_p m_p$ and $sum_f "momentum"_f = sum_p m_p v_(p,k)$,
and because $sum nabla hat(w) = 0$ one particle's internal forces add up to zero on every axis. A particle adds only to
the arrays of its own set (@sec-material-sets). There is no fixed-point arithmetic: every sum is a plain double added in
the order of @sec-fixed-order.

The face also records which plate sides reached it, `sides_reaching`: the side of each particle that reached it, in
order of first appearance. At most two sides are kept (`kMaxSidesAtFace`, enough for one plate); a third is the error
`kTooManySidesAtFace`. The filled faces of @sec-filled-faces are made once for each side in this list.

#procedure(
  [`ParticlesToGrid`, the particles of one set give the faces mass, momentum and force],
  <proc-particles-to-grid>,
  breakable: true,
  inputs: [the grid and a range of cell blocks, the grouped particles of a try, `material_is_counted` for the set,
    the solid sides and `outside_solid` at the start of the step, the internal force of each material that has one, and
    `min_weight_sum_at_face`.],
  outputs: [`GridFromParticles`: `mass`, `momentum`, `force`, `weight_sum`, `velocity`, `value_kind` and
    `sides_reaching` of every face the range owns; the numbers of faces that are `kFromParticles` and
      `kTooFewParticles`.],
  fails: [a check of step 1 or a weight error of step 2 or 3. The failures are reported in the order of the steps, and
    within a step the lowest particle id or face first. Nothing is published on failure.],
  ([Check inputs], [The mask must name at least one material and match the try. The grid version and the grouping
    (`CheckGrouping`: a position written after the grouping fails here as `kParticlesNotGrouped`) are checked. For the
    counted materials only, every position, velocity and fitted change must be finite, and every `mass` above 0 (a mass
    of 0, -0.0 or below fails). A NaN position is caught by the explicit
    finite check, because `NaN > limit` is false in the grouping check.]),
  ([Per particle and axis, three sums], [For each particle of a counted material and each axis, build the mask of
    @sec-same-side-weights and take $W$, $bold(G)$ and $bold(m)$ from the grid, into the working buffers. $W <= 0$ is
    `kNoFaceOnSameSide`.]),
  ([Per face, the ordered visit and four sums], [For each face of the range, visit the source cell blocks in
    increasing block index. Each block has its own partial of each of the four sums, started at zero and fed material
    by material in ascending `material_index` among the counted materials, each material in (cell place, id) order,
    among the particles of the cells `FindCellsNearFace` names. For each particle whose weight for the face is
    positive, record its side in `sides_reaching` (a third side is `kTooManySidesAtFace`); if the face is `same_side`,
    add to the four partials of @eq-face-sums. Then add the partials in increasing block index, starting at zero. The
    order of the additions is the contract of @sec-fixed-order.]),
  ([Value kind and velocity], [With the sums of one face: `weight_sum` equal to 0 gives `kNoValue`; `weight_sum` above 0
    and at or below `min_weight_sum_at_face` gives `kTooFewParticles` and velocity 0; otherwise `kFromParticles` and
    velocity `momentum / mass`.]),
)

*What the threshold counts.* `min_weight_sum_at_face` has no unit: it says how many particle shares reached the face,
and its default is 0, so any positive weight is enough. It is a count of shares, not of kilograms, because every liquid
cell holds about eight particles of its own size: the weight sum at a face is about the same at every size level, and
one threshold means the same everywhere. Heavier particles of coarse cells enter through $m_p$ only, so the sums above
reproduce a linear velocity field across a change of cell size whatever the particle masses.

== Two snapshots of the grid <sec-grid-snapshots>

The grid velocity changes many times in a step: internal forces, gravity, waves, solids, viscosity and pressure. The
transfer saves two copies, `SaveGridBeforeForces` right after `ParticlesToGrid` and `SaveGridAfterPressure` after the
solve (@sec-conventions names the moments). Each copy holds the face velocity and its `value_kind`, each face's own
side and `outside_solid` at its own pose of the solids (the start of the step for the first, the end for the second),
which faces are sources, and the filled faces of @sec-filled-faces. The particle's own motion is defined against the
first copy, and the velocity it keeps against both (Fei et al. [4] keep own motion in the velocity for the next step
and in the one that moves the particle, @sec-mix):

$ bold(v)_"own" = bold(v)_p - bold(v)^n_"grid", quad
  bold(v)_p^"next" = bold(v)^(n+1)_"grid" + alpha bold(v)_"own". $ <eq-own-motion>

Here $bold(v)_p$ is the particle's `velocity.for_next_step` before the step, $bold(v)^n_"grid"$ the grid velocity at the
particle in the snapshot before forces, $bold(v)^(n+1)_"grid"$ the one after pressure, and $alpha$ the
`own_motion_kept`. Everything the grid did between the two snapshots reaches the particle exactly once, whatever $alpha$
is. To see why the first snapshot comes before the forces, let a particle fall freely: it moves with the grid, so
$bold(v)_p = bold(v)^n_"grid"$ and the own motion is 0, and in the step the grid gains $bold(g)_"grav" Delta t$, so
$bold(v)_p^"next" = bold(v)_p + bold(g)_"grav" Delta t$, as it should. Saved after gravity instead, the first snapshot
would already hold $bold(v)_p + bold(g)_"grav" Delta t$, the own motion would be $-bold(g)_"grav" Delta t$, and the
particle would get $(bold(v)_p + bold(g)_"grav" Delta t) - alpha bold(g)_"grav" Delta t = bold(v)_p + (1 - alpha)
bold(g)_"grav" Delta t$: gravity would be counted only as $(1 - alpha)$ times, so with $alpha = 1$ a falling particle
would never speed up (@fig-grid-snapshots).

#figure(
  grid-snapshots-figure(),
  placement: auto,
  caption: [One step of a freely falling particle. The grid velocity at the particle (line) rises by
    $bold(g)_"grav" Delta t$ between the two snapshots (dots), so the rise reaches the particle once. A snapshot saved
    after gravity (hollow dot) would give an own motion that cancels the rise.],
) <fig-grid-snapshots>

== Filled faces <sec-filled-faces>

A particle on one side of a plate cannot read a face of the other side, and it should not read a face no particle
filled. It reads such a face through a value made for its side, the filled face (`FilledVelocity`). A particle on
side $s$ reads face $f$ directly when $f$ is `same_side` for it at the snapshot's pose and its `value_kind` is
`kFromParticles` or `kFromSolve` (a face that a pressure solve wrote); otherwise it reads the value filled for $s$. A
face is filled once for each side in `sides_reaching`, not once for the face: a face that a particle on one side reads
directly may still be filled for a particle on the other. The faces a fit may use are the source faces: faces of the
same set, of the same axis, with `is_source` set, which holds for `kFromParticles` and `kFromSolve` faces and never for
`kTooFewParticles` or `kNoValue`. A face another set filled is never a source here.

#procedure(
  [filling one face for one side, `FillKind`],
  <proc-fill-face>,
  inputs: [a face and a side $s$ in its `sides_reaching`; the saved velocity, kinds, sides and `outside_solid`; the
    solids at the snapshot's pose.],
  outputs: [the `FilledVelocity` of the face for $s$: a velocity along the face's axis and its `FillKind`.],
  fails: [no source face and no solid of side $s$ at the face (`kFaceCannotBeFilled`).],
  ([Source faces], [From the grid's face search (`BuildFaceSearch`, `FindNextFace`), in its order: the faces of the same
    axis that are sources, `outside_solid` and of side $s$, whose centre is within the radius of step 2, counted in
    widths of the filled face's cell, for each radius tried.]),
  ([Fit at three radii], [Fit $v approx c_0 + bold(c) dot "offset"$ to the source faces, with offsets in cell widths:
    every source, in the search order, feeds a running Givens QR of the lines (1, offset, $v$) (a 4 by 4 triangle and
    its right side: fixed memory, however many sources; radius 3 has 125 same-size sources and radius 4 has 343). The
    rank comes from a column-pivoted QR of that 4 by 4 triangle; a pivot at or below `kFillPivotTolerance` ($10^(-10)$)
    times the largest means rank loss. Try the radii 2, 3 and 4 cell widths in order, until the fit has full rank
    (`kFitted`, the value $c_0$).]),
  ([Nearest source or solid], [Rank loss at every radius: copy the nearest source face, ties to the lowest
    `FacePlaceIndex` (`kNearestSource`). With no source face at all, use the velocity of a solid of side $s$ at the face
    (`kSolidVelocity`); with none, `kFaceCannotBeFilled`.]),
  ([Solid correction], [If a solid of side $s$ is at the face and its normal has a part along the face's axis, form the
    velocity vector at the face centre: this axis from step 2 or 3, the other axes with a non-zero normal part fitted
      the
    same way, the rest from the solid. Then remove the motion into or out of the solid:
    $v <- v - ((bold(v) - bold(u)_"solid") dot bold(n)) n_k$, with $bold(n)$ the `normal_out_of_solid`, $n_k$ its part
    along the face's axis and $bold(u)_"solid"$ the solid's velocity at the snapshot's own time.]),
)

The radii are the same for every material: the fit tries 2, 3 and 4 cell widths, and a particle that would otherwise
follow the grid only (@sec-grid-to-particles) finds a fit more often. Stomakhin et al. [18] put solids on a staggered
grid; the solid
correction here removes the motion into or out of the solid at the face. Source faces are found through the grid's face
search
instead of scanning every face, and the snapshot stages read source faces up to 4 cell widths away (@sec-fixed-order).
@fig-filled-face shows one face filled for a particle across a plate.

#figure(
  filled-face-figure(),
  placement: auto,
  caption: [The correction at a filled face $f$: the fitted velocity loses its part along the plate's normal
    $bold(n)$ and keeps the part along the plate.],
) <fig-filled-face>

*After the pressure.* The second snapshot fills in the same way, with sides and solids at the end pose, and one more
rule.
A particle in a cell the solve solved (`cell_was_solved`) reads directly only faces the solve corrected (`was_solved`);
its other faces are filled from solved sources. A particle outside the solved cells, such as spray, reads every
usable face. Each face and side therefore has two after-pressure entries: the plain one, as before forces, and
`filled_from_solved`, whose sources are the faces that are sources and were solved. The second entry is written for
every such face, because a particle in a solved cell reads faces up to its reach. A face with no solved source
gets the solid velocity if a solid of side $s$ is at the face, and otherwise `kNoSolvedSource` with velocity 0, which
is not an error: a far spray face that nothing solved never fails the stage. Only a particle in a solved cell that reads
a `kNoSolvedSource` entry fails, as `kFaceCannotBeFilled`. The old code applied this rule in one scene mode only, where
it cut the volume drift of a moving solid from 2.11 % to 0.051 %; here it is unconditional. A set that no solve writes
(snow, springy solids) passes no `was_solved`: every usable face is read directly or filled once, and
`filled_from_solved` stays empty.

== Grid to particles <sec-grid-to-particles>

The second half of the transfer gives each particle the grid velocity at its position and two descriptions of its
variation. For one particle and one axis, over all the nearby faces of the set (each has a value in both snapshots,
read directly or filled, so none is left out) with the weights $hat(w)_f$ scaled over all of them, write $u^n_f$ and
$u^(n+1)_f$ for the values read in the two snapshots, $bold(m)$ for the mean offset and $bold(r)_f$ for the centred
offset, both from the formulas of @eq-same-side-weights run over all the nearby faces, and

$ S = sum_f hat(w)_f bold(r)_f bold(r)_f^T, \
  bold(C)_(p,k) = S^(-1) sum_f hat(w)_f u^(n+1)_f bold(r)_f, \
  u^(n+1)_p = sum_f hat(w)_f u^(n+1)_f - bold(C)_(p,k) dot bold(m). $ <eq-fit>

The fitted change $bold(C)_(p,k)$ (`fitted_velocity_change`) is the best linear fit of the nearby velocities, the one
Jiang et al. [1] call the affine matrix; the grid solves $S$ by Cholesky in units of the particle's cell width and
returns `inverse_weighted_spread` in 1/m#super[2], so the three numbers here are in SI. The grid velocity before forces
is the same with $u^n_f$: it is the weighted mean minus the fit of $u^n_f$, with the same $S$, dotted with $bold(m)$.
The subtraction of $bold(C)_(p,k) dot bold(m)$ is the correction that makes a linear field come back exactly at the
particle even where $bold(m) != 0$: for $u_f = a + bold(b) dot (bold(x)_f - bold(x)_p)$ the weighted mean is $a +
bold(b) dot bold(m)$, the fit is $bold(b)$ and the value at the particle is $a$. The old code multiplied by `4 /
cell_width` instead of $S^(-1)$, which is right only when $S = (h^2 \/ 4) bold(1)$; here the real spread is always used.

The exact change is a second matrix, made from the same values with the changes of the weights:

$ bold(L)_(p,k) = sum_f u^(n+1)_f nabla hat(w)_f. $ <eq-exact-change>

The exact change $bold(L)_(p,k)$ (`exact_velocity_change`) is the true derivative of the interpolated, scaled velocity,
so it is the one a material needs to know how its volume changes. It equals the gradient of a linear field only where
$bold(m)$ does not vary with the position, that is, in complete neighbourhoods; the docstring of the function says so.
The fitted change and the exact change are two different matrices, and the exact one is always returned.

#procedure(
  [`GridToParticles`, each particle of one set reads the two snapshots],
  <proc-grid-to-particles>,
  breakable: true,
  inputs: [the grid and a range of cell blocks, the grouped try, `material_is_counted`, the two snapshots of that set,
    and `cell_was_solved` or null.],
  outputs: [for each particle of a counted material, `GridAtParticle`: `grid_velocity_at_particle`, `own_motion`,
    `fitted_velocity_change`, `exact_velocity_change`, `grid_only_reason` and `carries_fitted_change`; the number of
    particles by reason.],
  fails: [a bad input (step 1); a snapshot of another set (`kWrongMaterialSet`); a particle in a solved cell that reads
    a
    `kNoSolvedSource` entry (`kFaceCannotBeFilled`).],
  ([Check inputs], [The mask, the set of both snapshots, the grouping and the positions of the counted materials, as in
    step 1 of @proc-particles-to-grid.]),
  ([Nearby faces and weights], [For each particle and axis, the nearby faces of the grid and their weights, as in
    @sec-same-side-weights but with no face left out.]),
  ([Read each face], [For each nearby face, the value in each snapshot: read directly, or the value filled for the
    particle's side (@sec-filled-faces); for a particle in a solved cell, after pressure, the solved-only entry.]),
  ([Means, spread, exact change], [The two weighted means $sum hat(w)_f u_f$, the spread $S$ of @eq-fit and the exact
    change $bold(L)_(p,k)$ of @eq-exact-change.]),
  ([Inverse spread and the two products], [Take $S^(-1)$ from the grid. A pivot at or below `kMinPivotShare` times the
    trace is `kSpreadNotInvertible`: both fits are dropped and the two grid velocities are the plain weighted means.
    Otherwise form $bold(C)_(p,k)$ for the after-pressure values and the same product for the before-forces values.]),
  ([Correct by the mean offset], [The grid velocity at the particle after pressure and before forces: each weighted
    mean minus its fit dotted with $bold(m)$.]),
  ([Reason and own motion], [`grid_only_reason` is the first of `kNewParticle` (added this step: no own motion yet),
    `kTooFewParticlesNearby` (a nearby face is `kTooFewParticles` in either snapshot),
    `kFilledWithoutFitBeforeForces` and `kFilledWithoutFitAfterPressure` (a nearby filled face is `kNearestSource` or
    `kSolidVelocity`) and `kSpreadNotInvertible` that applies, else `kNone`. With a reason, `own_motion` is 0, the
      fitted
    change is 0 and `carries_fitted_change` is false. Otherwise `own_motion` is $bold(v)_p - bold(v)^n_"grid"$ of
    @eq-own-motion.]),
)

== Mixing <sec-mix>

`MixParticleVelocity` gives the two velocities a particle carries (@sec-particle-velocities):

$ bold(v)_p^"next" = bold(v)^(n+1)_"grid" + alpha bold(v)_"own", quad
  bold(v)_p^"step" = bold(v)^(n+1)_"grid" + beta alpha bold(v)_"own". $ <eq-mix>

The shares $alpha$, `own_motion_kept`, and $beta alpha$, `own_motion_in_travel`, are two effective values, each between
0 and 1, and independent of each other; the second is a share of the own motion, not of the kept part. With a reason
other than `kNone`, both shares are 0 and `used_grid_only` is true. There is no constant 0.99 and no energy control in
this module. The old behaviour is `own_motion_kept` equal to $0.99 e$ everywhere and `own_motion_in_travel` equal to
$0.99 e^2$ where the old travel rule holds and 0 where it fails, with $e$ the artist's energy control; a scene that
wants the factor sets it itself. The old travel rule (the diagonal sum of the exact change positive, the distance to
the surface between minus one cell width and 0, more than one cell width from any solid) is a rule of each material,
and the materials module owns it.

== The order of the face sums <sec-fixed-order>

The face sums of @eq-face-sums are added in one fixed order, so that the result does not depend on the thread count or
the way the grid is cut into ranges, and, since both processors call the same formulas in the same order with
contraction off, the expected difference between them is zero (the GPU tests still compare within loose bounds). For one
face: for each source cell block, one running sum of doubles, started at zero and fed in the order cell place, then
stable id, with a block's materials taken one after the other in ascending `material_index` among the counted ones; then
the block sums are added in increasing block index, starting at zero. These are plain running sums, not the padded tree
of @sec-fixed-order-sums: the face sums are an exception to it (@sec-conventions). One writer for each face visits its
particles in this order, and a face has few contributors, so tree or chunk partials would only matter if one face had
thousands of them. A material outside the set is skipped, not visited with weight zero, so the sequence of additions of
one set is exactly the one that a try holding only that set's materials, in the same relative order, would give. The
partial of a block is its own, so a scheme where each block owns its partial gives the same bits.

*A worked example.* One face is reached by particles of two blocks. Block 0 contributes $10^16$ and then 1 to the
momentum; block 1 contributes $-10^16$ and then 1. A double near $10^16$ is a multiple of 2, so adding 1 to it is a tie,
which rounds to the even neighbour, and $10^16$ (or $-10^16$) is that even neighbour:

$ "partial"_0 = (0 + 10^16) + 1 = 10^16, \
  "partial"_1 = (0 + (-10^16)) + 1 = -10^16, \
  "sum" = (0 + "partial"_0) + "partial"_1 = 0. $ <eq-two-partials>

The sum is written as one partial for each source block, the partials added by block index. The face-owned loop, which
the CPU and the GPU both run, gives 0, and so would a later block-owned GPU scheme that sums each block on its own and
then merges. One running sum over the whole visit gives $10^16$, $10^16$, 0 and then 1, so 1, which a block-owned scheme
could not reproduce. Neither equals the exact 2; the contract picks the first. Batches do not change this: the batch
that owns a face loads every source block as its border, so the sources of a face are never split across batches. The
example is extreme on purpose: it shows that the order of additions is part of the answer (@fig-fixed-order).

#figure(
  fixed-order-figure(),
  placement: auto,
  caption: [One partial for each source block, added by block index, gives $0$ in both schemes; the running sum over
    the whole visit (not used) gives $1$.],
) <fig-fixed-order>

*Ranges and borders.* `ParticlesToGrid` for a range of blocks writes the faces the range owns and reads the particle
groups of its piece, which holds the range, its touching border (`BorderWidth::kTouchingCells`) and the touching
border of that border. The snapshot stages write faces of the range and read source faces up to 4 cell widths away
(`BorderWidth::kFourCellWidths`). `GridToParticles` writes particles grouped in the range and reads snapshot faces
within the particle's reach. A batched run loads those borders; a run of one piece passes all blocks; and the outputs
are identical, every field equal, either way. The sums of a particle are made inside the piece, for the particles of
the range and of the first touching layer, and they equal the whole grid's. A pass 2 failure is reported only for a
particle of the range, since a particle further out may have wrong sums that no face of the range reads. This needs
one more rule for what a batch writes back. A particle field that a stage reads in border blocks may be written back
to the whole try only if every stage of the pass that writes it sets it idempotently and every stage that reads it in
border blocks comes after every stage that writes it. Today that holds for `plate_side`, set once by
`ApplyPlateSides`. `ParticlesToGrid` reads `position`, `velocity.for_next_step`, `fitted_velocity_change`, `mass`,
`flags` and `plate_side` of border particles, and `rest_volume` and `internal_force_per_area` too; the step computes
the internal force in the border as well, so it sees the values of a run of one piece.

== Material sets <sec-material-sets>

A material set is the materials that share one grid velocity. Materials that do not mix are in different sets. All
liquids, and mixtures, are in one set, the liquid set: one grid velocity for every liquid, and liquids that do not
mix are kept apart by the pressure's material boundary. The gas markers are another set, and each snow or springy
solid, or a group the artist chooses, is another. Which materials form a set is the scene's decision, carried by the
step; the transfer honours only the mask `material_is_counted`. A step runs each stage once for each set:

```text
for set in material_sets (any order; the outputs do not depend on it):
  ParticlesToGrid(set), ComputeCellsFromParticles(set), SaveGridBeforeForces(set)
... forces, CollideSolids (the contact rule between sets at shared faces), the solves ...
for set in material_sets:
  SaveGridAfterPressure(set), GridToParticles(set)
```

A call reads the particles of counted materials only. No weight of a particle of another set is computed, so such a
particle can neither add to this set's sums nor cause `kTooManySidesAtFace`, `kNoFaceOnSameSide` or `kBadInput`
here. Sources, fills and directly read faces are the set's own. The solids at the faces are shared: one for each time,
for all sets. Both orders (@sec-fixed-order for faces, and the one of `ComputeCellsFromParticles` for cells) skip the
uncounted materials, so a set's outputs equal those of a try that holds only that set's materials. Every output records
the set's key, and a stage handed an array of another set returns `kWrongMaterialSet`. The set holding the liquid
leaves the gas markers out of its face and cell sums: markers change neither the liquid's face velocity nor its mixture
density and sensed volume ratio. The gas set's faces carry the markers' velocity only, and its face `mass` is a sum of
marker weights, not kilograms. A scene with one set passes all ones and behaves as if sets did not exist. For a
moving solid there is no sum: it enters only through the solids at faces at the two times.

Each extra set costs memory per cell block (240 face places and 64 cell places): `GridFromParticles` 61 B per face,
14 640 B; the snapshot before forces 67 B per face, 16 080 B; the snapshot after pressure 115 B per face, 27 600 B (67
B,
16 080 B, for a set that no solve writes, which has no `filled_from_solved`); and the cell sums $(24 + 8 I)$ B per cell
for $I$ scene ingredients, 1 536 + 512 $I$ B. That is 59 856 + 512 $I$ B per cell block, about 60 kB, or
48 336 + 512 $I$ B for a set no solve writes. Nothing in these figures is per particle: the `GridAtParticle` buffers are
per
material, and the working buffers of the three sums are reused by the sets in turn.

= Pressure: where the liquid is and how it is pushed <sec-pressure-module>

A liquid cannot be squeezed, so in every cell the liquid flowing in must equal the liquid flowing out. After the forces
have changed the grid velocity this is no longer true. The pressure module finds one pressure number per cell whose
push on the faces restores the balance, and applies that push to the velocity. To write the balance equations it first
decides where the liquid is: which cells hold liquid, how much of each face piece a solid blocks, and how far the liquid
surface is from each cell. This part of the paper follows that order. @sec-liquid-surface says where the liquid is,
@sec-pressure gives the equation of one cell and the velocity correction that follows from it, @sec-tension adds surface
tension, @sec-pressure-law lets a cell be squeezed a little, and @sec-air-pockets deals with the air that the liquid
encloses. @sec-pressure-solve then solves the equations of all cells and checks the result, and @sec-open-sea pulls the
velocity near the sides of the domain toward a wave. @sec-coupled-solve puts blocking materials and sealed gas into the
same solve, and @sec-solve-in-batches solves it when the grid does not fit on the processor.

The module owns `FindLiquidSurface` and the `GeometrySnapshot` it returns (one for each try, read by the pressure
equations and by later stages), the distance to the liquid surface, the boundary between two liquids that do not mix,
the `PressureEquations`, surface tension as a jump in pressure, the `PressureLaw`, the air pockets, the solve and its
check, the terms of blocking materials and sealed gas, the solve in batches and the open-sea relaxation. It does not
own the grid and its face pieces (@sec-grid), the velocity before the pressure, the mixture density and the sensed
volume ratio of a cell (@sec-transfer), or the solid shapes and the distance to a solid (@sec-contact). It never reads
the surface that is drawn on the screen.

== Where the liquid is <sec-liquid-surface>

*Distance to the surface.* At a point, `distance_to_surface` says how far the point is from the liquid: negative inside
the liquid, positive in the air, zero on the surface. It is computed from the particles, not from a stored surface:

$ d_"surf" (bold(x)) = min_p (|bold(x) - bold(x)_p| - r_p), $ <eq:distance-to-surface>

where the minimum runs over the particles near $bold(x)$ and $r_p$ is the particle's radius: the number
`particle_radius_in_cell_widths` times the width $h_l$ of the particle's size level $l$. The value is capped at two cell
widths, so a point far from the liquid reads the cap and not the true distance. This is the distance of the corners and
of the cell centres; the curvature reads another field at its own points, described below. Only particles of counted
materials are read: liquids, never gas markers or blocking materials, which reach this module as `SolidCoverage`.
The particles near a point are found by walking the tree of cell blocks, from the biggest blocks that the ball of the
cap plus the largest particle radius touches into their smaller blocks, and leaving out a block that is farther than the
distance found so far plus that radius, not by looking at every particle. A minimum is exact in any order, so no
ordering rule is needed, and the GPU, which runs one thread for each corner and centre, gives the CPU's bits unless a
value is NaN, which fails its item.

The radius is chosen so that no point inside a liquid cell reads as air. Every liquid cell holds about eight particles
of its own size (@sec-adjust-count), each standing for one eighth of the cell. A corner of a cell is
$sqrt(3) h \/ 4 approx 0.43 h$ from the nearest of them, where $h$ is the cell's width, and with the default radius of
half a cell width this is less than $r_p$, so the distance at every corner and every centre of a liquid cell is
negative. This is the idea of Gibou et al. [23], who read the distance to the surface at the end of a face next to air;
here it is built from particles because every liquid cell holds some.

That holds only while the particles stay near their places. A point inside the liquid is covered when one of its eight
nearest particles is within $r_p$ of it. On the lattice of eight per cell the nearest are $0.433 h$ away, and the field
still covers the point after each particle has moved by at most $r_p \/ sqrt(3) - h \/ 4 = 0.039 h$ along each axis.
With each coordinate moved by up to $0.2 h$, one nearest particle leaves the ball with probability 0.396, and the
point reads air when all eight do, $0.396^8 = 6.0 times 10^(-4)$ for each point: about one point in an 8 cell
drop and nine in a 16 cell drop. Such a point is only just out (its distance is below $0.05 h$), but it is a hole, an
air cell with pressure 0 inside the liquid. So a point whose distance is at least 0 and below $r_p$, and whose six
neighbours one cell width away along $plus.minus x$, $plus.minus y$ and $plus.minus z$ all read below 0, is taken
as liquid, and its distance is the largest of those six (the one nearest 0). Each of the six is computed from the
particles, not read from an array, so the value depends on the point alone and is the same on every thread and on both
processors. The rule changes nothing at a real surface, where some neighbour along an axis is air, and nothing at a
point outside one ball, since a ball is convex and cannot hold both neighbours of an axis while it excludes the
point; the lattice drops of 8 and 16 cells give the same field to the bit. A neighbour in a solid or beyond a closed
edge of the grid holds no particle, because no particle can be there, so the field reads air there although nothing is
air: such a wall neighbour is skipped by the walk, it neither ends it nor counts among the largest, and the largest is
taken over the others. The wall is the one that the surface cells read: for a point at a cell centre a closed face
piece or a cell across whose centre is in a solid, for a point at a corner a solid distance at the neighbour of 0 or
less, and beyond the grid a closed face piece of the grid edge. A neighbour beyond an open edge of the grid, the sky,
is air. The rule holds wherever the point is: a point inside a solid whose only liquid neighbour is the cell beside it
takes that cell's value, so a cell with a sliver of fluid reads liquid. The particles cannot tell that sliver from a
thin layer of air: a liquid top under a solid that covers the cell above it (a lid), with the cell's centre in the
solid, reads liquid too when the air layer is up to about half a cell thick ($0.5 h$ for a top on a grid plane;
measured at $0.25 h$), and a lid over the whole top leaves no free surface: the liquid is then a sealed blob, whose
pressure is fixed only up to a constant that comes from the carried pressure, not from the air. This is a resolution
limit of the cell classification, not guarded, since the sliver beside a wall at depth is the more common case. The
walls are read whenever the solid distance is given, with or without a surface tension. The rule closes a void
narrower than two cell widths on every axis: a layer or a tube of air one cell wide stays open, against a wall too, and
a bubble of one cell is closed, which is below what the cell classification resolves. What stays open is a point whose
outward neighbour is air: a dent of the surface (0 to 3 cells in a drop of 16 cells).

*A distance for the curvature.* The curvature of the surface (@sec-tension) is read from second differences of a
distance field, at the centre of a cell and at 18 points around it, and the field of @eq:distance-to-surface is too
rough for that. Its zero level is the surface of a union of balls half a cell wide, with the terraces of the particle
lattice and the staircase of the cells, and the second differences turn a roughness of height $a$ and wavelength $L$
into a curvature error of about $a (2 pi \/ L)^2$, which does not shrink with the radius $R$ of a drop, so the relative
error grows like $R$. Redistancing cannot help, since every redistancing keeps the zero level it starts from: even the
exact distance to the union of balls gives a drop of 8 cell widths a pressure inside that is off by 430 % at its worst
cell, and a drop of 16 widths by 990 %. So the curvature records hold a smoothed particle distance. Each cell place
keeps the liquid of the particles inside it, $V_c = sum_p V_p$ and $bold(M)_c = sum_p V_p (bold(x)_p - bold(c))$ with
$V_p = (h_p \/ 2)^3$ the rest volume of a particle of size level width $h_p$ and $bold(c)$ the cell centre
(`CellLiquidMoments`, 32 bytes), so the liquid centroid of the cell is $bold(m)_c = bold(c) + bold(M)_c \/ V_c$. At a
point $bold(x)$, with the smoothing radius $s = 4 h$ and $h$ the width of the cell whose record is being filled, the
cells whose centroid lies within $s$ of $bold(x)$ give

$ W = sum_c V_c k_c, quad bold(S) = sum_c V_c k_c bold(m)_c, $

with the weight $k_c = (1 - |bold(x) - bold(m)_c|^2 \/ s^2)^3$,

and $rho = |bold(x) - bold(S) \/ W|$ is the distance from $bold(x)$ to the weighted centre of the liquid around it. For
a half-space of continuous liquid seen from the height $D$ above its surface (negative inside), $rho \/ s = G(b)$ with
$b = -D \/ s$ and

$ G(b) = (1 - b^2)^5 / (10 (Q(b) + 128 \/ 315)), $

$ Q(t) = t - 4 t^3 \/ 3 + 6 t^5 \/ 5 - 4 t^7 \/ 7 + t^9 \/ 9, $

which falls from 1 at $b = -1$ to $0$ at $b = 1$ and is $315 \/ 1280 = 0.246$ at $b = 0$. The distance is $d_s = -b s$,
with $b$ found from $G(b) = rho \/ s$ by 60 bisection steps (a fixed count, no table, the same bits on the CPU and the
GPU), and $d_s = s$ when no liquid is in reach. It is the distance exactly for a plane of continuous liquid; for a
sphere the level sets are spheres by symmetry, so the second differences read $2 \/ r$ as they do for $|bold(x)| - R$,
and the crossing interpolation does the rest. With the liquid of each cell taken at its centroid, the error against the
true height is $+0.04 h$ at the surface, $+0.13 h$ at 1.5 widths out, $+0.28 h$ at 2.5 widths out and $-0.08 h$ at 2.5
widths in: smooth, so the gradient of the 18 points stays 0.95 to 1.06 long, and every air cell beside a drop passes the
guard of @sec-tension. Roughness shorter than $s$ is smoothed away; a radius of 3 widths left a pressure error inside a
drop of 7 % and 20 % at 8 and 16 widths, and a radius of 5 widths shrank a small drop. The value of a record is read
from about 268 cell places, so a curvature cell costs about 5,100 reads. The centre of the record, and not the centre
distance of the cell, is the middle of the second differences. The weight of the curvatures at the crossing of a
liquid-to-air connection comes from the smoothed centres of both cells when the liquid one is below 0 and the air one
is not, and from the present centres of both otherwise, so a share never mixes two fields. What the smoothing cannot do
is to see a feature smaller than about 4 widths, or within about 4 widths of another surface: a drop of 4 widths reads
6 % too small inside and 5 % on average, and the field between two drops one width apart belongs to neither
(docs/known-open-physics.md). A drop from particles reaches the pressure of 2 $sigma \/ R$ inside within 2.5 % at 8
widths and 3.5 % at 16 widths for the cells 3 widths or more inside the surface, within 2 % on average over all cells,
and its worst cell, at the surface, is off by 34 % and 50 %: the roughness of particles half a cell apart is a floor
that a smoother particle surface, not a better distance, would lower.

*Beside a wall.* The particles end at the walls of a box, so the ball of $s = 4 h$ around a point within $s$ of a wall
holds no liquid beyond it, and the weighted centre of what is left lies on the wrong side: the flat free surface of
oil over water in a box read its height from 0.06 to 0.46 of a cell in the columns from the corner to the middle, and
the curvature at the wall column was $0.73 \/ h$, $1.08 \/ h$ in the corner. The smoothing therefore mirrors the
liquid across the closed walls. For each curvature record, the code searches from the record's cell along each of the
three axes, up to 4.5 widths of the record's cell each way (measured along the axis, so that across a size step as many
faces are crossed as lie within that distance), for a *wall*: a face piece that a solid closes whole (open area 0 by
the rule of @sec-liquid-surface, on the grid edge or inside the grid), or the zero of the solid distance between two
probes,
which are the cell's centre and the faces of the cells the line crosses (linear, so exact for a plane off the grid
planes). An open grid edge, the sky or the frontier of a sparse grid, is not a wall: a drop with an open edge two
widths away would see a phantom drop four widths away, and the interior pressure error of a drop of 8 widths would go
up from 1.30 % to 2.11 %. The planes found, at most two on an axis, make the *mirror box* of the record, and all 19
values of the record read it, so their second differences stay one field. A point past a plane is first folded back
into the box (a triangle wave when both planes are present), so the field is even across the wall. Then the sums run
over the liquid of the box and its mirror images: a cell whose liquid centroid is outside the box is left out (its
liquid is another fluid's), and every other cell adds its liquid once for each image of its centroid across the planes
(per axis, the centroid $m$ and $2 P - m$ for one plane $P$; $m + 2 k L$ and $2 "low" - m + 2 k L$ for two planes a
width $L$ apart) that lies within $s$ of the folded point. For a point $bold(x)$ in the box, $|bold(x) - g(bold(m))|
>= |bold(x) - bold(m)|$ for every image $g$, so an image within $s$ comes from a cell within $s$: the walk reads no
new cell, and its pruning of blocks stays exact. A record with no plane takes the same sums in the same order as
before, bit for bit. A flat surface of lattice liquid then stays flat to the wall, to round-off: every column of the
box reads the same top share, 0.456628 on one size level and 0.454890 on two (the tests assert the columns equal to
$10^(-12)$ and the values to $10^(-6)$; the model of the method gives a spread of $1.4 dot 10^(-14)$), the curvature at
the wall, one in, two in and in the corner is below $10^(-9) \/ h$ in the tests ($4 dot 10^(-14) \/ h$ in the model),
and the box at rest keeps the hydrostatic pressure to 0.06 Pa and the velocity to $10^(-6)$ m\/s in the tests (model:
$7 dot 10^(-12)$ Pa and $10^(-15)$ m\/s), where it was off by 170 Pa and 2.8 cm\/s. The mirror is exact for a free
surface perpendicular to a wall that is an axis plane; it imposes a contact angle of 90 degrees, and a tilted surface
that meets a wall reads a curvature in the wall column, measured in C++ for the surface cell under the surface: $-0.04
\/ h$ at slope 0.1 and $-0.13 \/ h$ at slope 0.25 (the model: $-0.05$ and $-0.13$), $-0.01$ and $-0.09$ one column
in, below $0.05 \/ h$ from the second column; a slanted or curved solid is read as the planes where the axes cross
it; a layer shallower than two widths reads $+0.18 h$ at one width (docs/known-open-physics.md). A liquid cell whose
face piece is closed by a solid, on the grid edge or inside the grid, has a wall across that side, not air; so does a
liquid cell whose neighbour across the side has its centre inside a solid (the solid distance at the centre, from the
neighbour's eight corners, is 0 or less), whether or not the face piece is closed. A solid that begins in the near half
of the next cell, or in the near half of the last cell of a closed grid edge, leaves the face piece open and a sliver of
fluid in the neighbour, but the neighbour is no air. Likewise a dry cell beyond a sheet inside the grid is not air for
it. Such a side is no surface side, neither in the choice of the curvature cells nor in @proc-find-liquid-surface,
through one function for both, and an air cell in a solid, or beyond a closed face piece, touches no liquid across it,
so it gets no record. The search of the mirror still finds that wall, at the linear zero of the solid distance between
the probes, and a deep wall cell is no surface cell, so the full ball whose direction is round-off is never read for
a curvature.

*Two liquids that do not mix.* For each liquid material that touches another, the same distance is computed from that
material's particles only, in a field of its own. Between two materials $a < b$ the distance to their boundary is
$(d_a - d_b) \/ 2$, at corners and at centres: negative on the side of $a$. A face piece between two liquid cells
whose two centre values differ in sign is crossed by the boundary, and the boundary lies at the `low_share` $b_"low"
\/ (b_"low" - b_"high")$ of the way from the low centre to the high centre, where $b_"low"$ and $b_"high"$ are the
boundary distances at the two centres. The `low_share` is raised to at least 0.05 like the liquid share below. The
curvature of the boundary is read as in @sec-tension from the boundary distance, in the low cell, signed so that it is
positive when the low liquid bulges out. A cell within two touching steps of a cell of the other sign of the one
material's distance, on either side, therefore also gets its smoothed distances at the curvature points. The density in
series and the jump across such a boundary follow Kang, Fedkiw and Liu [24] (@sec-pressure).

*Liquid cells and their volumes.* A cell is `kLiquid` when the distance at its centre is negative and its
`filled_volume` is positive. To find that volume, the cell is cut into six tetrahedra that share the diagonal from
corner 0 to corner 7: {0, 1, 3, 7}, {0, 1, 5, 7}, {0, 2, 3, 7}, {0, 2, 6, 7}, {0, 4, 5, 7} and {0, 4, 6, 7}, where
bit 0 of a corner number is the x side, bit 1 the y side and bit 2 the z side. Inside one tetrahedron both
`distance_to_surface` and `distance_to_solid` are linear in the four corner values, so the part of it with liquid
distance below 0 and solid distance above 0 is an exact shape that can be clipped and measured by a formula. The
`filled_volume` of the cell is the sum of those parts. Its `air_volume` is the sum of the parts where both distances
are above 0. A solid or a liquid surface that lies on grid planes has distance exactly 0 at the corners on a plane, so
a tetrahedron can have all four of its distances equal to 0 while the open space fills it. Such a tetrahedron is not
read from its own corners alone, because then the result would depend on which diagonal cuts the cell. A tetrahedron
whose four solid distances are all 0 is open when any of the eight corners of its whole cell has a solid distance above
0, and blocked otherwise: a cell with one plane low and one high on adjacent axes keeps its whole volume. A cell whose
eight corners are all 0 is blocked, so a channel one cell wide between two solids on grid planes is closed: corner
values cannot tell it from a solid one cell thick, so solids that keep such a channel open must be thick or off the
grid planes. A tetrahedron whose four liquid distances are all 0 holds liquid when any of the eight corners of its whole
cell has a liquid distance below 0. When none has, it holds air if any of the eight corners has a liquid distance above
0, so an air pocket with its faces on grid planes keeps its whole volume; with all eight at 0 it holds neither. Every
other tetrahedron is clipped where its linear distance is 0. The solid may have any shape, because only its distance at
the corners is read.

A cell that a solid or the surface crosses is a `partly_filled_cell` (@fig-partly-filled-cell). When a scene has a
viscous ingredient, the
liquid part of each tetrahedron (it is convex, since both distances are linear in it) is cut further by the three
mid-planes of the cell, and the volume of each piece goes to the cell eighth it lies in. The eight values add up to
`filled_volume` within rounding. The same clipping gives the centre and area of the solid's surface that liquid
touches inside the cell (`liquid_covered_solid_centre`, `liquid_covered_area`), and for a face piece the centre of its
open part under liquid (`liquid_covered_open_centre`). That surface is the boundary between open space and solid in
the cell. A triangle of three cell corners at solid distance 0, faced by the open fourth corner of its tetrahedron, is
solid surface only when it lies inside the cell and the tetrahedron on its other side has its fourth corner below 0,
as on a plane x = y through the cell's diagonal. Between two open tetrahedra it only joins corners that a solid
touches, and in a cell face it either belongs to a face counted whole below or only touches a solid, as at the opening
of a pit. Each cell face whose four corners are all at solid distance 0 counts as solid surface, whole, when the cell
has a corner at solid distance above 0: corner values cannot tell it from a face that solids only touch along two
opposite edges, and it is taken as solid, as the areas below close it. A face is cut by the liquid distance triangle
by triangle, with the triangles of a face piece: a triangle whose three liquid distances are all 0 is wet when any
corner of the cell has a liquid distance below 0, and dry otherwise, so a floor under liquid whose surface lies on grid
planes is wet whole. A polygon inside a tetrahedron is cut where the liquid distance is below 0, except when the liquid
distance in that tetrahedron is a multiple of the solid distance, so that the polygon lies in the liquid surface: it
is then wet whole when the open corners of the tetrahedron are in liquid and dry when they are in air, and when they
lie on the surface too, the cell's corners decide as for a face. For solids and liquid surfaces whose boundaries in a
cell lie on grid planes or on one plane through cell corners, the volumes, areas and centres are then the true ones,
whichever way the scene is mirrored or turned. The viscosity solve reads these; the pressure does not.

#figure(
  partly-filled-cell-figure(),
  placement: auto,
  caption: [A cell that a slanted solid and the liquid plane cross: all six tetrahedra share the diagonal from corner
    0 to corner 7, and the liquid part of each one is clipped exactly, as the cut shows in the first. A face
    piece is cut along its own diagonal into two triangles.],
) <fig-partly-filled-cell>

*Areas, from one source.* A face piece is cut into two triangles along the diagonal that the tetrahedra give it. Its
`open_area` is the part of the triangles whose solid distance is above 0, and its `air_open_area` the part of that
whose liquid distance is above 0. A triangle whose three solid distances are all 0 follows the same rule as a
tetrahedron: it is open when any of the four corners of its whole face piece has a solid distance above 0, and blocked
otherwise, so a face lying in a solid plane (all four corners 0) is closed and a piece with two adjacent edges on solid
planes is open whole. A piece between two solid planes, perpendicular to both, has all four corners at 0 and is closed.
A triangle whose three liquid distances are all 0 holds liquid when any corner of its piece has a liquid distance
below 0; when none has, it holds air if any corner has a liquid distance above 0, and with all four at 0 it holds
neither. The flow that a moving solid carries through the blocked part of the
face piece is

$ "solid_volume_rate" = \
  ("area" - "open_area") dot "solid_normal_velocity", $

counted along the face's +axis like the flow through the open part. Each face piece is clipped from its own four
corners, so the area of a big face is the sum of its pieces by construction. No other function of the solver computes an
open area or a flow through a solid: the equations, the correction, the check, the viscosity solve and the coupling
copy these numbers. This is the solid-fluid coupling of Batty et al. [21] and Ng et al. [22], which count the open and
the blocked parts of a face; here the parts are cut exactly in a face of any shape. The solids module divides the
blocked part between the four corners of the piece with `ComputeBlockedCornerAreas`, from the same two triangles, so
its corner areas add up to $"area" - "open_area"$.

*The pressure distance.* The pressure difference between two cells acts over the distance between their centres. Between
two liquid cells (`kLiquidToLiquid`) the `pressure_distance` is the `center_distance`: half the width of each cell, also
across a change of size. Between a liquid cell and an air cell (`kLiquidToAir`) the pressure is known only at the
surface, so the distance is cut at the surface. With the two centre distances $d_"liquid" < 0$ and $d_"air" > 0$,

$ theta = d_"liquid" / (d_"liquid" - d_"air"), \
  "pressure_distance" = theta dot "center_distance", $
<eq:liquid-share>

where $theta$ is the `liquid_share`, the part of the way from the liquid centre to the air centre that lies in the
liquid (Gibou et al. [23]). A surface that lies very near the liquid centre would give a share near 0 and a huge
`flow_per_pressure`, so the share is raised to at least `kMinLiquidShare`, 0.05, and each raise is counted in
`lengthened_distance_count`.

Between a big cell and four small ones the pressure distance is found piece by piece (@fig-face-piece-flow).

#figure(
  face-piece-flow-figure(),
  placement: auto,
  caption: [Each of the four face pieces of the big cell carries its own flow and its own `pressure_distance`, the
    sum of $d_"low"$ and $d_"high"$ measured from the two centres; where the other end is air, the distance
    stops at the surface, the `liquid_share` of the way.],
) <fig-face-piece-flow>

*Two limits.* A thin solid that leaves liquid on both of its sides inside one `kLiquid` cell cannot be described by
the cell's single pressure: that is the error `kCellSplitBySolid`, and the remedy is smaller cells. The curvature that
the surface-tension steps need, and the step limit that goes with it, are in @sec-tension.

#procedure(
  [`FindLiquidSurface`, where the liquid is in one try],
  <proc-find-liquid-surface>,
  breakable: true,
  inputs: [the grid and a range of cell blocks, the grouped particles of counted materials, the solid coverage, the
    `step_duration`, the largest surface tension of the scene (0 skips the curvature and the step limit), the lightest
    density, whether the scene has a viscous ingredient, and the try number `step_try`, which is not 0.],
  outputs: [the `GeometrySnapshot` of the range: the distances to the surface and to the solid, the cell contents, the
    `filled_volume` and `air_volume` of every cell, the `open_area`, `air_open_area`, `solid_volume_rate`,
    `pressure_distance` and `liquid_share` of every face piece, the curvature of every surface cell, and, with a viscous
    ingredient, the cell eighths and the liquid-covered centres. It carries the mark `step_try`.],
  fails: [a value is not finite or out of range (`kBadInput`, `kNotFinite`), an input is of another grid version
    (`kWrongGridVersion`), the particles moved since they were grouped (`kParticlesNotGrouped`, step 1), the distance is
    flat at a surface cell (`kSurfaceDirectionUnclear`, step 6), a thin solid splits a liquid cell
    (`kCellSplitBySolid`, step 8), or the step is longer than the surface-tension limit
    (`kStepTooLongForSurfaceTension`, step 7), a call it runs on fails (`kRunOnCallFailed`), or an internal check
    fails (`kInternalFault`). When several fail, the one reported is the first in the fixed order
    of @sec-conventions. On failure the mark stays 0, so no snapshot of these buffers is valid and every later reader
    fails with `kWrongStageOrder`.],
  ("1", [Distance to the surface], [At every corner and centre that a later step reads, take the minimum of
    @eq:distance-to-surface over the particles of the counted materials in the 27 blocks around the point's block,
    capped at two cell widths. At the centre and the 18 curvature points of each curvature cell, take the smoothed
    particle distance $d_s$ of the cell liquid moments within four cell widths of the cell, which a first pass over
    every cell place of the grid has summed.]),
  ("1b", [Boundary between two liquids], [For each liquid material that touches another, repeat step 1 with that
    material's particles only. Between materials $a < b$ the boundary distance is $(d_a - d_b) \/ 2$, at corners and
    centres. A face piece between two `kLiquid` cells whose centre values differ in sign is crossed: its `low_share` is
    $b_"low" \/ (b_"low" - b_"high")$ from the boundary distances $b_"low"$ and $b_"high"$ at its two centres,
    raised to at least 0.05. Take its curvature as in step 6 from the boundary
    distance, in the low cell, positive when the low liquid bulges out, and its surface tension from the pair of
    materials.]),
  ("2", [Liquid cells], [A cell is `kLiquid` when its centre distance is negative and its `filled_volume` is
    positive.]),
  ("3", [Volumes], [Cut each cell into the six tetrahedra on the diagonal from corner 0 to corner 7. In each, clip the
    part with liquid distance below 0 and solid distance above 0, and add up its volume to `filled_volume`; add up the
    part with both distances above 0 to `air_volume`. A tetrahedron whose four solid distances are 0 is open when
    any corner of its cell has a solid distance above 0, and blocked otherwise (a cell with all eight at 0 is blocked,
    so a one-cell channel between two walls on grid planes is closed); one whose four liquid distances are 0 holds
    liquid when any corner of its cell has a liquid distance below 0, else air when any corner has a liquid distance
    above 0, else neither.]),
  ("3b", [Cell eighths and liquid-covered centres], [Only with a viscous ingredient. Cut the liquid part of each
    tetrahedron by the three mid-planes of the cell, and give each piece's volume to its cell eighth. Take the centre
    and area of the solid's surface where the liquid distance is below 0: the polygon where the solid distance is 0
    in each tetrahedron, except a triangle of three cell corners at solid distance 0, which counts only inside the
    cell with a corner below 0 across it; and each cell face whose four corners are at solid distance 0, whole, when
    the cell has a corner above 0. Cut such a face by the liquid distance triangle by triangle (a triangle with three
    liquid distances 0 is wet when any corner of the cell is below 0, else dry), and a polygon of a tetrahedron by the
    liquid distance, or, when the liquid surface lies on it, take it whole when the tetrahedron's open corners are in
    liquid. Take also the centre of the open part of
    each face piece under liquid. The clipping formulas are those of steps 3 and 4.]),
  ("4", [Areas], [Cut each face piece into two triangles along the diagonal that the tetrahedra give it, from its
    own four corners. `open_area` is the part with solid distance above 0, `air_open_area` the part of it with liquid
    distance above 0, and `solid_volume_rate` is the blocked area times the solid's velocity along the face normal.
    A triangle with three solid distances equal to 0 is open when any corner of its face piece has a solid distance
    above 0, and blocked otherwise, so a piece lying in a plane or between two solid planes is closed; with three
    liquid distances equal to 0 it holds liquid when any corner of its piece has a liquid distance below 0, else air
    when any corner has a liquid distance above 0, else neither.]),
  ("5", [Pressure distance], [For a face piece between two liquid cells, `pressure_distance` is `center_distance`.
    For one between a liquid cell and an air cell, take the `liquid_share` of @eq:liquid-share, raise it to the
    floor of 0.05 (counting each raise in `lengthened_distance_count`) and multiply it by `center_distance`. The two
    centre values of @eq:liquid-share are the smoothed centres of the two cells' curvature records when a cell has one
    and its sign is the sign of the centre distance, else the centre distances.]),
  ("6", [Curvature], [For every liquid cell that touches air, and for every `kAir` cell that touches liquid, from the
    centre and the 18 curvature points of its record (smoothed distances) at the cell's own width, take the gradient
    and the second derivatives by centred differences and form the curvature of @eq:curvature. A gradient of a liquid
    cell shorter than `1e-8` is `kSurfaceDirectionUnclear`. An air cell takes the curvature only when the length of its
    gradient, from the six face points, is at least 0.9; otherwise it has no curvature, and no failure. A cell that has
    a curvature has `has_surface_curvature` true; every other cell holds 0 and false.]),
  ("7", [Step limit], [Over the surface cells, take $sqrt((rho_"low" + rho_"high") h^3 \/ (4 pi sigma))$, a quarter
    of the period of the shortest surface wave a cell can hold, and keep the smallest. A `step_duration` above it is
    `kStepTooLongForSurfaceTension`.]),
  ("8", [Thin solid], [A `kLiquid` cell with liquid on both sides of a thin solid is `kCellSplitBySolid`.]),
)

== The pressure equation of one cell <sec-pressure>

The pressure of a cell is the number $p$, in Pa, that makes the liquid flow in equal the liquid flow out once the
velocity has been corrected by the pressure. Papers write the balance of a cell as the condition that the velocity
field spreads out nothing from the cell; here it is a balance of volumes per second, and `flow_imbalance` is inflow
minus outflow, in m³/s. The equations of all cells are the `PressureEquations`; the equation of one cell is its
`cell_equation`, and each face piece that couples it to a neighbour is a `cell_connection`.

*A connection.* The pressure difference of two cells accelerates the liquid between their centres. For a face piece
with the low cell and the high cell on its two sides, the liquid on the path between the centres is the part $d_"low"$
in the low cell and the part $d_"high"$ in the high cell, and the two parts add up to the `pressure_distance`. The parts
are in series, so their resistance to acceleration adds, and the density of the whole path is

$ rho_f = (rho_"low" d_"low" + rho_"high" d_"high") / (d_"low" + d_"high"), $ <eq:face-density>

the `face_density`. The parts are half the width of each cell, or, at a boundary between two liquids, the parts
$d_"low" = "low_share" dot "pressure_distance"$ and $d_"high" = (1 - "low_share") dot "pressure_distance"$, with the
`low_share` of @sec-liquid-surface. At an end that is air, the density of the liquid cell alone is used. Then

$ "velocity_per_pressure" = (Delta t) / (rho_f dot "pressure_distance"), \
  "flow_per_pressure" = "open_area" dot "velocity_per_pressure". $

The first number is how much a pressure difference of 1 Pa changes the velocity on the face piece in one step, in m/s,
and the second how much it changes the flow through the open part, in m³/s. A liquid cell with no particle in it has
`mixture_density` 0; it takes the density of the touching `kLiquid` cell with mass that has the lowest cell place, and
if none touches it, the `lightest_density`.

*The two kinds of end.* At a connection between two liquid cells the other end is that cell's own pressure. At an end
that is air, the other end is the `reference_pressure`, a pressure that does not move with the solve:

$ "reference_pressure" = p_"air" + sigma kappa_"x", \
  "pressure_jump" = 0, $

where $sigma kappa_"x"$ is the surface tension times the curvature at the crossing of the connection (@sec-tension), so
surface tension is counted once. The
air pressure $p_"air"$ is taken from the first of these that applies, in this order. If the air cell belongs to a
sealed gas blob, the connection is a connection to the blob and its other end is the pressure of the blob plus $sigma
kappa_"x"$ plus the `gas_pressure_above_background`, the amount by which the blob's gas is above the background pressure
of the gas around it. Otherwise, if the air cell holds tracked gas (`holds_tracked_gas`), it is the
`gas_pressure_above_atmosphere` of that cell, which is the pressure committed at the end of the last step because the
gas solve runs after the liquid's: one step late. Otherwise, if the cell is in an enclosed and resolved air pocket, it
is the pocket's `pressure_above_atmosphere` (@sec-air-pockets). Otherwise it is 0, the atmosphere; this includes the
air beyond the edge of the grid, and a face piece at the edge of the grid with open area has air at atmosphere on its
other end. At a boundary between two liquids there is no reference pressure, and the surface tension is a jump
instead: $"pressure_jump" = -sigma kappa_"x"$ with the curvature of the boundary at its crossing, and no viscous term,
because the joint solve of a viscous scene carries the viscous stress itself.

*What a cell receives.* With $s = +1$ for the low cell of a face piece and $s = -1$ for the high cell, the flow through
the piece counts as outflow of the low cell and inflow of the high cell. The flow in the velocity before the pressure
is `open_area` times `velocity_before_pressure` plus the `solid_volume_rate`, so

$ "flow"_f = "open_area"_f dot "velocity_before_pressure"_f + \
  "solid_volume_rate"_f, \
  "flow_imbalance_before_pressure" = - sum_f s_f "flow"_f. $ <eq:flow-imbalance>

Every face piece of the cell is in the sum. A cell that was given extra volume to make (below) has the
`added_volume_rate`, in m³/s, and a cell that can be squeezed has a `squeeze_allowance` (@sec-pressure-law).

*The equation.* We ask that after the correction below the cell's balance holds: the new inflow minus outflow, plus the
added volume, minus the volume the cell has been squeezed by, is 0. Writing the new flows through the pressures gives,
for the cell with pressure $p$ and the connections $f$ with the other-end pressure $p_f$ (the pressure of the other cell
or the reference pressure),

$ "squeeze_allowance" dot p + \
  sum_f "flow_per_pressure"_f (p - p_f) = \
  "added_volume_rate" + \
  "flow_imbalance_before_pressure" + \
  "squeeze_allowance" dot p_"carried" - \
  sum_f s_f "flow_per_pressure"_f "pressure_jump"_f. $ <eq:pressure>

Here $p_"carried"$ is the `carried_pressure`: the pressure that the cell had at the end of the last step, to which a
squeezed cell returns. The left side is the part that depends on the pressures; the right side is what the forces and
the solids have left to balance. A `kGas` cell has the same equation as a `kLiquid` cell. The terms of one cell are
added in a fixed order: its own term (the `squeeze_allowance` term and the part of each connection that multiplies $p$),
then the connections by ascending `face_piece_index`, then the faces of blocking materials by ascending
(`face_piece_index`, `material_set`), then the terms of sealed gas blobs by ascending `face_piece_index`. One thread
adds all the terms of one cell. The faces of blocking materials, such as snow, and the sealed gas blobs enter the
equations of the solve in this way; their terms are given in @sec-coupled-solve, not here. A cell that
pushes a free solid has one more term, added on the left side: $Delta t$ times the cell's own force and torque on the
solid for each unit of pressure, each divided by the solid's mass or by its inertia at the start of the step, and
multiplied by the sum over all cells that push the same solid, taken in the solid's sorted order, of each cell's force
and torque times that cell's pressure. It couples the cell to every other cell that pushes the solid.

*A check of the signs.* Take two cells of one size with the density $rho$ and the centre distance $d$, whose only
opening is the face piece between them, of area $A$, and give that face the velocity $u > 0$ from the low cell to the
high cell. Then `flow_imbalance_before_pressure` is $-A u$ for the low cell and $+A u$ for the high cell, there is no
squeeze, and the equation of the low cell reads $g (p_"low" - p_"high") = -A u$ with $g = A Delta t \/ (rho d)$. So
$p_"high" - p_"low" = rho d u \/ Delta t$: the pressure is higher where the flow arrives, as it must be to stop it. The
equation of the high cell is the same equation with its signs turned, so the two equations are compatible (they are the
same one) and fix only the difference of the two pressures, which is the free constant that blobs deal with below.

*The correction.* The pressure acts on the velocity of the face piece with the same area, the same density and the same
distance as the equation:

$ "velocity_after_pressure" = \
  "velocity_before_pressure" - \
  "velocity_per_pressure" dot \
  (p_"high" - p_"low" - "pressure_jump"), $ <eq:correct>

with the `reference_pressure` for the pressure of an end that is air. A face piece with no connection takes
`velocity_before_pressure` unchanged. A higher pressure on the high side slows a flow toward it, and a jump that is
positive pushes the other way. To see why the solution of @eq:pressure fits, put @eq:correct into the balance of the low
cell: the flow through each piece changes by $-"flow_per_pressure" (p_"high" - p_"low" - "pressure_jump")$, which is
what the connection terms of @eq:pressure add. What is left of the balance, computed from the corrected velocity only,
is
$ "volume_error" = "flow_imbalance" + \
  "added_volume_rate" - \
  "squeeze_allowance" dot (p - p_"carried"), $

in m³/s; it is 0 in every cell where the equation holds exactly. How much of it is tolerated is decided with the solve.

*The added volume rate.* The particles carry the amount of liquid, and a particle can end a step slightly denser or
lighter than it should be. The pressure gives such a cell an `added_volume_rate` that pulls its volume ratio back to the
target ratio: with the `sensed_volume_ratio` of the cell,

$ "raw_rate" = (ln "target_volume_ratio" - ln "sensed_volume_ratio") / "correction_duration", \
  "added_volume_rate" = "clamp"("raw_rate", plus.minus "max_rate"). $

Inside a sealed blob (below) the volume cannot change, so the rates of its cells are first shifted by one number
$lambda$ so that the filled volumes times the clamped rates add up to 0: $lambda$ is found by 64 bisections of the
condition $sum "filled_volume" dot "clamp"("raw_rate" - lambda, plus.minus "max_rate") = 0$.

*Blobs and the free constant.* If every cell of a connected set of equations has no air end, pressure appears
in the equations only as differences, and adding one number to every pressure of the set changes nothing: the equations
fix the pressure up to a constant, as in the check above. A blob is such a connected set of equations; its label is the
smallest `cell_index` of its cells. Cells are in one blob when they are joined by connections, by pushing the same free
solid, by a face of a blocking material with an equation at both ends, or by belonging to the same sealed gas blob. A
blob is one of three kinds. It `kHasReferencePressure` when any of its connections has a reference end: the constant
is then fixed by the air. Otherwise it `kCanBeSqueezed` when any `squeeze_allowance` in it is above 0, or when it is
joined to a sealed gas blob: the squeeze term makes the equations definite. Otherwise it is `kSealed`. A sealed blob can
absorb no net volume, so the sum of the right sides of its equations, its `incompatible_volume_rate`, must be 0. If
its size is above `max_volume_error_rate` times the `filled_volume` of the blob, the build fails with
`kSealedBlobVolumeMismatch` and reports the rate. Below that limit the solve works on the part the blob can absorb; the
rest stays visible in the `FlowImbalanceReport`, because the check never subtracts it. No cell is pinned to a pressure.
After the solve, `pressure_offset` shifts the pressure of a sealed blob so that its volume-weighted mean equals the
volume-weighted mean of its `carried_pressure`. The pressure of a still pond then does not jump from step to step, and
it does not depend on the order of the cells. The totals of a blob are sums in the fixed order of @sec-fixed-order-sums:
per cell block its members in ascending order, then `math::TreeSum` over the block partials in ascending block order.

== Surface tension as one jump <sec-tension>

The surface of a liquid pulls itself tight, with the force $sigma$ per metre of its length, the `surface_tension` in
N/m.
A curved surface therefore presses its liquid: the pressure just inside is higher than the pressure just outside by
$sigma kappa$, where $kappa$ is the curvature of the surface, in 1/m, positive when the liquid bulges out (a drop). The
equations of @sec-pressure carry this once. At an end that is air it enters the `reference_pressure` and the
`pressure_jump` is 0; between two liquids it is the `pressure_jump` $-sigma kappa_"x"$ of the boundary, and no other
term for the curvature exists. The jump belongs at the surface, so the curvature is the value there, $kappa_"x"$ at the
crossing of the connection, not the value at the centre of a cell.

*Curvature from 18 points.* For each liquid cell that touches air, and each air cell that touches liquid, the
`surface_curvature` is found from the distance at the centre of the cell and at 18 curvature points: the points at one
cell width $h$ from the centre along an axis (6 points) or along two axes (12 points), listed by z, then y, then x,
without the centre and without the 8 corners. They lie
at the cell's own width also beside a change of cell size, and they are points, not neighbouring cells. With them,
centred differences give the gradient $bold(g)$ and the matrix of second derivatives $H$ of the distance field: along
an axis $g_a = (d_(+a) - d_(-a)) \/ (2 h)$ and $H_(a a) = (d_(+a) - 2 d_0 + d_(-a)) \/ h^2$, and between two axes
$H_(a b) = (d_(+a +b) - d_(+a -b) - d_(-a +b) + d_(-a -b)) \/ (4 h^2)$. With $bold(n) = bold(g) \/ |bold(g)|$,

$ kappa = sum_a (H_(a a) - n_a (H bold(n))_a) / (|bold(g)|). $ <eq:curvature>

This is how fast the unit normal $bold(n)$ of the surface spreads out: for a ball of radius $R$ it is $2 \/ R$ at the
surface. The distance field is flat at a surface cell when $|bold(g)| < 10^(-8)$, and the direction of the surface is
then unclear:
`kSurfaceDirectionUnclear`. An air cell is stricter: a distance field has a gradient of length 1, a clean one
around a ball of eight cell widths keeps it above 0.99, and the 18 points of an air cell reach one cell farther from the
surface than those of a liquid cell, so near a second surface they span the kink between the two distance fields,
where the length falls far below 1 (0.08 at the worst air cell of two drops of 8 widths radius whose surfaces are one
width apart, with a curvature of $-22 thin 800$ 1/m where $2 \/ R$ is 250 1/m). An air cell takes a curvature only when
$|bold(g)| >= 0.9$, taken from the six face points. A shorter gradient, down to none (a layer of air one cell thick
between two liquids, where the two surfaces are equally near at its middle), is no failure: the cell has no curvature,
holds 0 with `has_surface_curvature` false, and its connections take the curvature of their liquid cell. A cell that
is neither of the two kinds holds 0 and false too. A 0 with the flag true is a flat surface, and is used as a
curvature.

*Curvature at the crossing.* The distance field has the curvature of the surface through the cell's centre, and a
centre lies up to one cell width $h$ from the surface: for a ball of radius $R$ the curvature at a centre at the signed
distance $d$ from the surface (negative inside) is $2 \/ (R + d)$, which differs from $2 \/ R$ by $d \/ R$ to first
order. A pressure jump taken from the liquid cell alone would therefore be wrong by about $h \/ R$. The liquid-to-air
connection joins the liquid centre to the air centre, and the surface crosses that line at the `liquid_share` $s$ of
the way from the liquid centre (step 5 of @sec-liquid-surface), so the curvature there follows from the two centres by
linear interpolation:

$ kappa_"x" = (1 - s) kappa_"liquid" + s kappa_"air". $ <eq:curvature-at-crossing>

The $s$ here is the share before the floor of 0.05 is applied, $d_"liquid" \/ (d_"liquid" - d_"air")$ from the two
centre distances: the floor lengthens the pressure distance for the flow, and where it applies it would put the
crossing off its place by up to 0.05 of the distance, a first order error. With the share before it is raised the
error of the interpolation is of second order in $h \/ R$, so it falls by a factor of four when the radius doubles: on
a ball of 8, 16 and 32 cell widths the worst relative error of $kappa_"x"$ is 0.31 %, 0.089 % and 0.021 %, where the
raised share left 0.109 % at 32 widths. The two curvatures are those of the two cells of the piece, each at its own
width, so a size step in between needs nothing more. An air cell that has no curvature (`has_surface_curvature`
false: no curvature points, or a gradient shorter than 0.9) and the air beyond the edge of the grid, which is no cell,
give $kappa_"x" = kappa_"liquid"$. At a boundary between two liquids the same interpolation weights the curvatures of
the two cells by the share of the line before it is raised (@sec-liquid-surface). This is Kang, Fedkiw and Liu's [24]
way of reading the curvature where the jump is applied.

*A step that is too long.* Surface tension is applied at the start of a step, so a step longer than a quarter of
the period of the shortest surface wave that a cell can hold (wavelength $2 h$) lets the surface oscillate with
growing size. Over the surface cells, the
smallest of

$ Delta t_sigma = sqrt(((rho_"low" + rho_"high") h^3) / (4 pi sigma)) $

limits the step, and a longer `step_duration` is `kStepTooLongForSurfaceTension`; the remedy is a shorter step.

== The pressure law and the squeeze allowance <sec-pressure-law>

A real liquid is squeezed a little by a pressure, and a solver that lets it be squeezed a little copes better with
sudden loads. The `PressureLaw` says how much. Its kinds are `kCannotBeSqueezed`, and two laws in which the pressure
$p$ above the atmosphere follows from the volume ratio $J$, the current volume divided by the rest volume, with
$K_0 = rho_0 c_0^2$ from the `rest_density` $rho_0$ and the `rest_sound_speed` $c_0$:

$ p = - K_0 ln J quad "(`kSteadyStiffness`)", \
  p = K_0 / 7 (J^(-7) - 1) quad "(`kStiffensUnderPressure`)". $

Papers call the first Hencky's law and the second the Tait law, with exponent 7.
The `bulk_stiffness` $K = -J thin d p \/ d J$ is how many pascals the liquid needs for one unit of relative volume loss
at the pressure it is at: it is $K_0$ all the time for the first, and $K_0 + 7 p$ for the second, which stiffens as the
pressure rises. A pressure below $-K_0 \/ 7$ is outside the second law: `kPressureLawOutOfRange`, which is also the
error whenever a `kLiquid` cell's $K$ is not above 0. For a mixture of ingredients, $1 \/ K$ is the sum over the
ingredients of the volume share of each divided by its stiffness, at the `carried_pressure`.

*Where it enters.* A cell of volume $V$ squeezed from the carried pressure to $p$ in a step of $Delta t$ loses the
volume $V (p - p_"carried") \/ K$, that is, it gives back or takes in that much per step. In the balance of a cell this
is the term

$ "squeeze_allowance" = V / (K Delta t), $ <eq:squeeze-allowance>

in m³/(Pa s), multiplying $p - p_"carried"$ in @eq:pressure. A liquid that cannot be squeezed has $K$ infinite and
`squeeze_allowance` 0: the equation then has only differences of pressures. The term makes the equations definite
wherever it is above 0, which is why a blob that has a squeezable cell is no longer sealed. The same form, with the
stiffness of a gas, is what Kwatra et al. [26] use to avoid the time step limit of sound; the gas solve, which reuses
it, is described with the gas.

== Air pockets <sec-air-pockets>

Air above the liquid is at the pressure of the atmosphere. But air that the liquid has closed in, such as a bubble or an
upturned glass, is not: it is pressed by the liquid around it. The `FindAirPockets` stage finds the connected bodies of
air cells and gives each a class and a pressure.

*Openings.* Two air cells are joined when their shared face pieces have `air_open_area` above 0. An opening on the top
side of the domain, or through a face piece at the edge of the grid that is marked `grid_edge_is_open_to_sky`, leads to
the atmosphere. An opening into any other cell that is not allocated leads to an unknown frontier. The mark is not
decided by which cell blocks exist, because the grid can only index blocks that exist: it comes from a flood from the
open top, through space that has no cell block and touches no solid, and it is stored on the face piece at the edge
of the grid. A cell that holds tracked gas (`holds_tracked_gas`) is not an air cell here: it joins no pocket
(`pocket_of_cell = kNoAirPocket`), and an opening into it leads to the gas, whose pressure the liquid reads at its
surface (@sec-pressure). One cell is never both an air pocket and tracked gas.

*Classes.* The label of a pocket, its `blob_id`, is the smallest `cell_index` it contains. A pocket is `kVented` if any
opening leads to the atmosphere. Otherwise it is `kUnknownFrontier` if any opening leads to an unknown frontier,
and otherwise `kEnclosed`.

*History.* A pocket that closes and moves must keep its gas. The overlap of an old pocket and a new one is the sum,
over the cells they share, of the smaller of the two `air_volume`s. A tracked pocket shares out its gas amount,
$V_"rest" p_"rest"^(1 \/ gamma)$ with the `heat_ratio` $gamma = 1.4$, in proportion to its overlaps, and the shares
add. The `blob_id` goes to the receiver with the largest overlap that is resolved and enclosed; ties go to the larger
overlap, then to the lower old `blob_id`. Gas that reaches a vented pocket, a pocket that is too small or no pocket is
recorded in the `BlobHistory`; gas that reaches an unknown frontier is `kAirPocketFateUnknown`. A newly enclosed,
resolved pocket with no gas starts at `atmosphere_pressure`, 101325 Pa.

The three classes are drawn in @fig-air-pockets.

#figure(
  air-pockets-figure(),
  placement: auto,
  caption: [The enclosed bubble is closed in by liquid, the vented pocket reaches the sky, and the pocket on the
    right opens into a block that does not exist and touches a solid, so no one knows where its opening
    leads.],
) <fig-air-pockets>

*Pressure.* An enclosed pocket that is resolved follows

$ p = p_"rest" (V_"rest" / V_"air")^gamma, \
  "pressure_above_atmosphere" = p - p_"atmosphere", $ <eq:air-pocket-pressure>

with $V_"air"$ the `air_volume` of the pocket, summed over its cells. A pocket is resolved when the radius of a ball of
its volume, $root(3, 3 V_"air" \/ (4 pi))$, is at least `min_radius_in_cells` (2) times the width $h$ of the widest cell
in the pocket; a smaller pocket is at the atmosphere. Only enclosed resolved pockets use @eq:air-pocket-pressure; every
other pocket is at the atmosphere. A pocket makes the step shorter too: with its radius $r$, the step must stay below
$0.5 r sqrt(rho \/ (3 gamma p))$, or `kStepTooLongForAirPocket` is the error.

== Solving for the pressure <sec-pressure-solve>

@eq:pressure written for every cell at once is one large system of equations. Each connection adds to it a term of the
form $g (e_a - e_b)(e_a - e_b)^T$ with $g > 0$ (the same term with one end only at an air end), so the system is
symmetric and positive semidefinite: positive definite in every blob that has a reference end or a squeezable cell, and
definite up to a constant in a sealed blob. That is the kind of system the conjugate gradient method solves: it improves
the pressure by one direction per iteration, each direction chosen to be independent of the earlier ones in the sense of
the equations. Alone it is slow on a large grid, because a change in one cell spreads by about one cell per iteration.
The cure, as in McAdams, Sifakis and Teran [25] and in Wang, Sun and Zhu [6] for cells of mixed sizes, is to correct
every iteration by one pass down and up a ladder of coarser sets of equations. Papers call it a multigrid V-cycle; here
each set is a rung, and the ladder is only a helper of the conjugate gradient method, so it needs to be symmetric and
positive but not exact.

*The ladder.* Rung 0 is the cell equations themselves. Each rung above it merges the cells of the rung below into
coarser cells, and the equations of a coarser cell are plain sums of those of its members: its `squeeze_allowance` is
the sum of theirs, and the connection between two coarser cells is the sum of the connections between their members.
A connection to an air end adds its `flow_per_pressure` to the own weight of the coarser cell. The terms of free
solids are left out of the ladder, the connections of a sealed gas blob stay reference ends, and the faces of blocking
materials stay in; the conjugate gradient method still sees all of them, so the answer is the same and only the speed
is affected.

The merge follows the size levels of @sec-cell-sizes. A rung takes the smallest cells still present, the siblings of
one big cell, and merges the eight of them into their big cell. When only cells of size level 0 remain, a rung merges
the cells whose `cell_coord` halved is the same, $floor("cell_coord" \/ 2)$ along each axis, with a floor that is also
right for negative coordinates (`grid::ComputeBigCell`). A merge never crosses a blob, so a coarser cell has members of
one blob only. The members of a coarser cell lie in one cell block, since a block is 4 cells wide and aligned, so rung 1
is built block by block, and the deeper rungs are built from rung 1 with the stable order of @sec-stable-order: by blob,
then by merged cell id.

On each rung the pass has the same three parts. Down: one damped local pass, weighted Jacobi with the weight 2/3, which
for each cell takes the error of its own equation divided by its `own_weight`, the number that multiplies the pressure
of the cell in its equation, and applies two thirds of it; then the errors of the members are added into their coarser
cell. At the end of the ladder: a blob that has at most 32 coarser cells is solved directly, by Cholesky decomposition
of its equations. Up: the value of each coarser cell is copied to its members, and one more weighted Jacobi pass
follows. A blob that has at most 32 cells at rung 0 passes to rung 1 unchanged and is solved there, not smoothed at
rung 0. The direct solve has room for a fixed number of values; a blob that does not fit takes one pass down and one
up at its last rung instead, counted in `blobs_without_direct_solve`.

@fig-pressure-ladder shows the merges for a blob of mixed sizes.

#figure(
  pressure-ladder-figure(),
  placement: auto,
  caption: [Rung 1 merges the small siblings into their big cell first (four in this slice, eight in 3D); rung 2
    merges cells whose halved coordinates agree. The gather is the pass down the ladder and the copy to the
    members is the pass back up.],
) <fig-pressure-ladder>

*A sealed blob.* The equations of a sealed blob fix its pressure only up to a constant, and they can be solved only if
the right side adds up to 0. No cell is pinned. The right side of the conjugate gradient method has the total of each
sealed blob removed, shared among its cells in proportion to `filled_volume`. The pass down and up removes the mean of
each sealed blob from its result. Inside the direct solve of a sealed blob, and only there, one cell is grounded to
make the small system definite.

*The iteration.* Write $A$ for the left side of @eq:pressure as an operator on the pressures, $bold(b)$ for its right
side and $L$ for one pass down and up the ladder. Starting from the pressure $bold(p)$ of the last step, one iteration
is

$ bold(r) = bold(b) - A bold(p), quad bold(z) = L bold(r), \
  rho = bold(r) dot bold(z), \
  bold(d) = bold(z) + (rho / rho_"before") bold(d), \
  bold(q) = A bold(d), quad alpha = rho / (bold(d) dot bold(q)), \
  bold(p) <- bold(p) + alpha bold(d), \
  bold(r) <- bold(r) - alpha bold(q), $ <eq:pressure-iteration>

where $bold(r)$ is the error of the equations, the first direction is $bold(z)$, and $rho_"before"$ is $rho$ of the
iteration before. If $bold(d) dot bold(q) <= 0$ or $rho <= 0$, the equations are not positive and the solve stops with
`kEquationsNotPositive`. Every `iterations_per_progress_read` iterations (8 by default), and before the first, the solve
reads its progress and the flag `cancel_requested`; when the flag is set it stops with `kCancelled`. The operator $A$
includes the terms that the ladder leaves out: for a free solid the term $Delta t$ times the push of the cell on the
solid, times the solid's inverse mass applied to the sums of the pushes of all its cells. A `push` is the force and
torque that 1 Pa in a cell puts on the solid. The term of a sealed gas blob is subtracted in the same way, as one
rank-one term for each blob.

*Sums in a fixed order.* Every dot product, norm and total in the iteration is one partial sum for each cell block, its
elements added in ascending index, and then `math::TreeSum` over the block partials in the grid's fixed block order
(@sec-fixed-order-sums). The total of a group, such as a blob, a sealed gas blob, the pushes of a free solid or an air
pocket's volume, is the same: for each cell block the members of the group in ascending index, then `math::TreeSum` over
the group's block partials in ascending block order. The sum for one cell, its equation or a merge into a coarser cell,
is made by one thread, its own term first and then its members in ascending index. No sum depends on the order in which
threads run, on their number or on the size of the device, so the same input gives the same bits.

*The check, and when to stop.* The pressure is only as good as the velocity it gives, so the solve is judged by the
corrected velocity and by nothing else. The running error $bold(r)$ of the iteration is tested against the same limits
as the check, with $bold(r)$ in place of the `volume_error` (the limits are given below). When $bold(r)$ passes them,
the velocity is corrected with @eq:correct and the `volume_error` of every cell is computed from that velocity, with
the formula of @sec-pressure: the inflow minus outflow of the corrected velocity, plus the `added_volume_rate`, minus
the squeeze. The check then repeats the test from that velocity, and the result is accepted when in every cell $c$

$ |"volume_error"_c| <= \
  "max_volume_error_rate" dot "filled_volume"_c, $ <eq:volume-error-limit>

with `max_volume_error_rate` $= 2 dot 10^(-5)$ 1/s, and, if any `pressure_jump` or surface tension term is not 0, when
also $norm("volume_error")_2 <= 10^(-3) norm(bold(b))_2$ (the `jump_error_fraction` of the norm of the right side).
The second test is there because a jump or a surface tension term can make the right side large while the cells pass
the first. A running error drifts from the true one by rounding, so when the check fails the iteration restarts from the
true error $bold(b) - A bold(p)$ and a fresh first direction. A solve that is not accepted after `max_iterations`
(256) iterations is `kNotConverged`. There is no limit in absolute m³/s: the tolerance of a cell follows its own
volume. Pressures and velocities are written to the outputs only when the check passes.

*The volume budget.* The same sums report how much liquid the step made or lost: `net_volume_change` is $Delta t$ times
the signed sum of the `volume_error` of all cells, and `total_volume_change` is $Delta t$ times the sum of their
absolute values, both in m³. A sealed blob whose right side does not add up to 0, by less than the limit of step 16,
is given more than it can absorb; the solve works on the part it can absorb, and the rest, its
`incompatible_volume_rate`, stays here because the check never subtracts it.

*Who else solves.* One rule accepts every solve. The joint viscosity-and-pressure solve of Larionov, Batty and Bridson
[9], which a scene with a viscous ingredient runs instead of `SolvePressure`, has a loop of its own over the same
pieces: the `own_weight` with a `connection_scale` for each connection (no unit, 0 to 1; 1 when none is given), which
multiplies the `flow_per_pressure` of a connection in the `own_weight` and in the ladder, though the joint solve builds
no ladder (@sec-viscosity-solve); the push of the free solids; the correction; and the check above, whose acceptance is
the stop rule of that loop too. The gas solve calls `SolvePressure` on its own equations: a `kGas` cell has the equation
of a `kLiquid` cell, so the ladder, the iteration and the check are the same, with the right side the gas provides. The
liquid reads the pressure of gas at an air end from the gas's last committed step, one step late, because the gas solve
runs after the liquid's; where the liquid dominates this is harmless, and sealed gas blobs, which are solved with the
liquid, are the exception.

*Two liquids.* A boundary between two liquids that do not mix is one more connection. Its `face_density` is the series
density of the two shares of its `pressure_distance`, and its jump $-sigma kappa$ is on the right side of @eq:pressure.
The distance to the boundary is $(d_a - d_b) \/ 2$ with one distance for each material (@sec-liquid-surface), so the
boundary is sharp, as in Kang, Fedkiw and Liu [24]: the pressure jumps across it, and neither density nor pressure is
smoothed across it: each face takes the series density of its two sides. A cell near the boundary can still hold
particles of both liquids. The same ladder, iteration and check solve it. The second test of the check is the one made
for it.

#procedure(
  [`BuildPressureEquations` and `SolvePressure`, the pressure of every cell],
  <proc-solve-pressure>,
  breakable: true,
  inputs: [the `GeometrySnapshot` of the try, the `velocity_before_pressure`, the `carried_pressure`, the densities,
    surface tensions and `PressureLaw` of the scene, the `added_volume_rate` inputs, the solids' push terms, the
    `step_duration`, the solve limits, and a flag `cancel_requested`.],
  outputs: [the pressure of every cell, the `velocity_after_pressure` of every face piece, the `net_volume_change` and
    `total_volume_change` of the step, and a mark `step_try`.],
  fails: [an input is out of range or not finite (`kBadInput`, `kNotFinite`), of another grid version
    (`kWrongGridVersion`) or from another stage (`kWrongStageOrder`), a stiffness is not above 0
    (`kPressureLawOutOfRange`, step 14), a sealed blob cannot absorb its right side (`kSealedBlobVolumeMismatch`, step
    16), the equations are not positive (`kEquationsNotPositive`, step 19), a cancel is requested (`kCancelled`,
    step 19) or the check is not passed in `max_iterations` iterations (`kNotConverged`, step 21). On failure no
    output is published.],
  ("13", [Per connection], [For each face piece between two cells, take the `face_density` of @eq:face-density from
    the two parts of the `pressure_distance` (half widths, or the shares of a boundary between two liquids, or the
    liquid cell alone at an air end), then `velocity_per_pressure` and `flow_per_pressure`. At an air end set
    `reference_pressure` to the air pressure plus $sigma kappa_"x"$, with $kappa_"x"$ the curvature at the crossing
    (@sec-tension), and `pressure_jump` to 0, with the air pressure taken in
    this order: a sealed gas blob (the connection becomes a connection to the blob), the gas pressure of the last step
    for a cell with tracked gas, the pocket's pressure for an enclosed resolved pocket, else 0. At a boundary between
    two liquids set `pressure_jump` to $-sigma kappa_"x"$. A `kLiquid` cell with `mixture_density` 0 takes the density
    of the touching `kLiquid` cell with mass that has the lowest cell place, else the `lightest_density`.]),
  ("14", [Per cell], [Set `squeeze_allowance` to $V \/ (K Delta t)$, where for a mixture $1 \/ K$ is the sum over the
    ingredients of volume share over stiffness at the `carried_pressure`. Set `flow_imbalance_before_pressure` to
    minus the sum over the cell's face pieces of $s$ times the flow of @eq:flow-imbalance.]),
  ("15", [The cell equation], [Form @eq:pressure for each `kLiquid` and `kGas` cell, adding terms in this order: the
    own term, the connections by ascending `face_piece_index`, the faces of blocking materials by ascending
    (`face_piece_index`, `material_set`), then the terms of sealed gas blobs by ascending `face_piece_index`. At an air
    end the other pressure is the `reference_pressure`. Add the term of each free solid that the cell pushes.]),
  ("16", [Blobs and the free constant], [Label each blob by its smallest `cell_index` and join cells through
    connections, through a shared free solid, through blocking-material faces with an equation at both ends and through
    a shared sealed gas blob. Class it `kHasReferencePressure`, else `kCanBeSqueezed`, else `kSealed`. For a sealed blob
    take the sum of its right sides as `incompatible_volume_rate`; above `max_volume_error_rate` times its
    `filled_volume` the build fails with `kSealedBlobVolumeMismatch`. Pin no cell. After the solve shift each sealed
    blob by `pressure_offset`. Take blob totals as in step 20.]),
  ("17", [Volume correction], [For each cell take $"raw_rate" = (ln "target_volume_ratio" - ln "sensed_volume_ratio")
    \/ "correction_duration"$ and `added_volume_rate` as `raw_rate` clamped to $plus.minus$`max_rate`. In a sealed blob
    first find the shift $lambda$ by 64 bisections so that the sum of `filled_volume` times the clamped
    $"raw_rate" - lambda$ is 0.]),
  ("18", [Ladder], [Build the rungs: rung 0 is the equations, without free-solid terms, with the faces of blocking
    materials kept and with blob connections as reference ends. Merge by size level, then by
    $floor("cell_coord" \/ 2)$, never across a blob, with plain sums for the coarser equations. Remove each sealed
    blob's input total, shared by `filled_volume`. One pass is one weighted Jacobi pass with weight 2/3 down, a direct
    solve of each blob of at most 32 coarser cells (one cell grounded in a sealed blob), and one weighted Jacobi pass
    up, then the mean of each sealed blob is removed.]),
  ("19", [Iteration], [Iterate as in @eq:pressure-iteration. A dot product that is not above 0 where it must be is
    `kEquationsNotPositive`. Before the first iteration and every `iterations_per_progress_read` iterations (8 by
    default) read the progress and `cancel_requested`; a set flag is `kCancelled`. When the running error passes the
    limits of step 21, go to step 21; if the check fails, restart from the true error. The right side has each sealed
    blob's total removed, and the check uses the true right side.]),
  ("20", [Order of sums], [Make every dot product, norm and report total from one partial for each cell block and
    `math::TreeSum` over the block partials in the grid's block order. Make the total of a group from its members in
    each block in ascending index, then `math::TreeSum` over its block partials in ascending block order. Make the sum
    of one cell in one thread, own term first, then members in ascending index.]),
  ("21", [Correction and check], [Correct each face piece with @eq:correct, with the `reference_pressure` at a missing
    end, and let a piece with no connection keep `velocity_before_pressure`. From that velocity only, form
    `volume_error`. Accept when @eq:volume-error-limit holds in every cell and, if any jump or surface tension term is
    not 0, when the 2-norm of the `volume_error` is at most `jump_error_fraction` times that of the right side. Add up
    `net_volume_change` and `total_volume_change`. After `max_iterations` without acceptance fail with `kNotConverged`.
    Publish the pressure and the velocity only when the check passes.]),
)

== The open sea <sec-open-sea>

A scene with an ocean has waves coming in at one side of the domain and calming at another, so the water neither
piles up nor empties. At the side where waves enter, the open-sea side, and at the outlet, the grid velocity is pulled
toward a target, in a zone along the side. This follows the relaxation zones of Jacobsen, Fuhrman and Fredsøe [20]. It
runs before the pressure, so the `velocity_before_pressure` that @sec-pressure reads is the relaxed one. The zone
changes velocities and nothing else: no liquid leaves through either side, both stay closed in the pressure equations,
and the solve that follows removes whatever net flow the relaxation leaves.

*The zone and its weight.* A zone has a width, measured into the domain from its side, and a `pull_rate` in 1/s; a rate
of 0 turns the zone off. A face in the zone has a position $x$ that is 0 at the inner edge of the zone and 1 at the side
of the domain. The pull grows smoothly with $x$ along the `ramp`, which is 0 at the inner edge and 1 at the side and
has slope 0 at both, so the target is felt gradually and the zone shows no seam:

$ "ramp"(x) = x^2 (3 - 2x), \
  w = 1 - e^(-"ramp"(x) dot "pull_rate" dot Delta t), \
  u <- u + w (u_"target" - u). $ <eq:relaxation>

The velocity of the face moves the share $w$ of the way to the target. The exponential form is the exact answer of
relaxing at the rate $"ramp"(x) dot "pull_rate"$ while the target stays the same, so the pull over a time does not
depend on how it is cut into steps: two steps of half the length pull as one step does. For a face at $x = 1$ the weight
is $1 - e^(-"pull_rate" Delta t)$.

*Where a face lies.* The position $x$ of a face is measured along the axis of the zone's side: X for the left and right
sides, Y for the front and back, Z for the bottom and top. It comes from the coordinate of the face piece's centre on
that axis, and every face piece of the range that lies in the zone is pulled, whatever its own axis. A place that holds
no face piece, a face outside both zones and a face of a zone with rate 0 keep their velocity. A face in both zones,
which zones that overlap give, follows the open-sea zone when that zone is on.

*The targets.* At the outlet the target is 0. At the open-sea side it is the velocity of the wave at the face's position
at the end of the step, taken along the face's own axis. The wave is a second-order wave in water of finite depth: a
wave of the given `wave_height`, `wave_period` $T$, travel direction and phase, in water of the `water_depth` $D$ above
a flat bed, whose surface and velocity have a first part and a smaller second part at twice the frequency. In finite
depth the wave number $k$ that fits the period follows from the dispersion relation

$ omega^2 = g k tanh(k D), quad omega = 2 pi \/ T. $ <eq:dispersion>

With $y = k D$ and $q = omega^2 D \/ g$ this is $y tanh y = q$, which has one positive root. It is found once, by 64
bisections in $[0, q + 2 sqrt(q)]$, and $k = y \/ D$. A second-order wave carries a little water forward with it; in a
domain with closed sides that water must come back, so the target velocity includes a return current that cancels the
forward flow, and the zone adds no net water to the domain.

== Blocking materials and sealed gas in the same solve <sec-coupled-solve>

The liquid does not push alone. Snow and springy solids, the blocking materials, have a mass and a velocity of their
own where their particles block part of a face piece, and an enclosed pocket of gas is a stiff spring. Suppose the
solve took the velocity of the material and the pressure of the gas as given, and let each answer the liquid one step
later. The liquid has an added mass: the mass of liquid that must be accelerated when the body moves. When it is
larger than the body's own mass the lagged push makes every step's error larger than the step before, and no step
length cures that (Banks, Henshaw and Schwendeman [38]); the scheme is most fragile when neither side dominates
(Robinson-Mosher, Schroeder and Fedkiw [39]). Snow is lighter than the water it displaces, and a gas pocket answers a
push at once, so both are in that case. They therefore enter the solve of @sec-pressure-solve as terms of the
equations, and only what is said at the end of this section stays one step late. The tangential motion of a material
stays its own.

*A face of a blocking material.* On a face piece beside a `kLiquid` cell where the set's particles give a trusted
velocity, the material has a `BlockingMaterialFace` with its `blocked_area`, in m², and its `face_mass`, in kg, the
mass that moves with the face. A pressure difference between the two ends of the piece, the low end and the high end,
pushes this mass with the force `blocked_area` times that difference, so in one step it changes the velocity of the
material by $Delta t dot "blocked_area" \/ "face_mass"$ for each pascal, and the flow through the blocked area by

$ "material_face_weight" = (Delta t dot "blocked_area"^2) / "face_mass", \
  "blocking_material_velocity_after_pressure" = \
  "velocity_before_pressure" + \
  (Delta t dot "blocked_area") / "face_mass" dot (p_"low" - p_"high"), $
  <eq:material-face>

the weight in m³/(Pa s) and the velocity of the material's face in m/s. The weight has the shape of the
`flow_per_pressure` of a connection, so the face is a two-point term between its two ends. An end is solved when its
cell has an equation. The pressure of an unsolved end is 0 whatever the cell holds: gas and the pressure of an air
pocket push no solid. Each solved end gets the `material_face_weight` added to its own weight, and the flow of the
face replaces the part that the coverage of the solids had put there: with $s_e = +1$ for the low end and $-1$ for the
high end, `flow_imbalance_before_pressure` has $-s_e ("blocked_area" dot "velocity_before_pressure" -
"coverage_volume_rate")$ added to it, which removes the coverage part (it entered once) and adds the face's flow,
where `coverage_volume_rate` is the set's share of the `solid_volume_rate` of the piece. A face with two solved ends
also adds $-"material_face_weight"$ between them and so joins their blobs; a face with an unsolved end is a reference
end of its blob. A face with no solved end, with `face_mass` or `blocked_area` not above 0, is `kBadInput`.

This is the split of Fang et al. [40]: the internal force of the material acts first (`ApplyForces`), and then one
solve holds its inertia together with the liquid's. The velocity of the face after the solve is
`blocking_material_velocity_after_pressure`, written in the order of the input once the check passes, with an unsolved
end at 0. The flow it carries through the blocked area counts in the `volume_error` of each solved end, and the solids
module writes it into the set's grid velocity.

*A sealed gas blob.* Gas that touches liquid and is enclosed by it is a sealed gas blob, one more unknown of the
solve: its pressure $p_"gas"$, in Pa above the atmosphere. It acts as a spring. Gas that is compressed too fast to
exchange heat, with $p V^gamma$ constant and the `heat_ratio` $gamma = 1.4$, loses the fraction $1 \/ (gamma
p_"atmosphere")$ of its volume for each pascal, so in a step it gives up the volume $"gas_volume" (p_"gas" -
p_"gas,carried") \/ (gamma p_"atmosphere")$, and per second, as for a cell in @eq:squeeze-allowance,

$ "gas_squeeze_allowance" = "gas_volume" / (gamma p_"atmosphere" Delta t), \
  "gas_squeeze_allowance" dot p_"gas" + \
  sum_i g_i (p_"gas" - p_i) = "gas_right_side". $ <eq:sealed-gas-row>

The allowance is in m³/(Pa s), like that of a liquid cell. The papers write their equation without $Delta t$ in the
flow terms, with the term $"gas_volume" \/ (p thin Delta t^2)$ for their isothermal gas; FluidiTy uses the
`heat_ratio` $gamma$. Its flow terms are multiplied by $Delta t$ (since $g = A Delta t \/ (rho d)$), so its allowance is
the papers' term times $Delta t$, with $gamma$ in place of the isothermal law: $"gas_volume" \/ (gamma p thin Delta
t^2) dot Delta t = "gas_volume" \/ (gamma p thin Delta t)$ (Aanjaneya et al. [41] and Patkar et al. [42] couple
bubbles to the liquid in one solve for stability). The sum is over the connections $i$ whose air end is a
cell of the blob, with $g_i$ the `flow_per_pressure` of $i$, $p_i$ the pressure of its liquid cell, and the other end
of $i$ at $p_"gas" + o_i$, where $o_i = sigma kappa_"x" + "gas_pressure_above_background"$ is the offset of the air
cell. The right side is

$ "gas_right_side" = "inflow_gas" + "heat_volume_rate" + \
  "boundary_volume_rate" + \
  "gas_squeeze_allowance" dot p_"gas,carried" - sum_i g_i o_i, $

where $"inflow_gas" = sum_i -s_i ("open_area"_i dot "velocity_before_pressure"_i +
"solid_volume_rate"_i)$ with $s_i = +1$ when the air cell is the low end of the piece, `heat_volume_rate` is the
volume that heating adds to the gas, `boundary_volume_rate` the volume that solids moving into the blob through pieces
that are not liquid add, and $p_"gas,carried"$ the `pressure_above_atmosphere` the blob had at the end of the last step.

The unknown is removed exactly. Solving @eq:sealed-gas-row for $p_"gas"$,

$ "gas_pivot" = "gas_squeeze_allowance" + sum_i g_i, \
  p_"gas" = ("gas_right_side" + sum_i g_i p_i) / "gas_pivot", $ <eq:sealed-gas-elimination>

and the pivot is above 0. A liquid cell with a connection $i$ to the blob keeps $g_i$ in its own weight, once, as for
any air end; putting $p_"gas"$ of @eq:sealed-gas-elimination into its equation gives it $g_i o_i + g_i
"gas_right_side" \/ "gas_pivot"$ on the right side, and the operator subtracts $(g_i \/ "gas_pivot") sum_j g_j p_j$
from its left side: one term of rank one for each blob, like the term of a free solid, whose sum is the total of a
group in the fixed order of @sec-pressure-solve. All the cells joined to one gas blob are one liquid blob,
`kCanBeSqueezed` unless it has a reference end.

After the solve, $p_"gas"$ comes from the total of the group of $g_i p_i$ and is written to `sealed_gas_pressure`. The
equation of the blob is checked as a cell is: $|"inflow_gas" + "heat_volume_rate" + "boundary_volume_rate" -
"gas_squeeze_allowance" (p_"gas" - p_"gas,carried")|$ must be at most `max_volume_error_rate` times the `gas_volume`,
with the inflow taken from the corrected velocity; the largest such rate is `max_sealed_gas_volume_error_rate`, and it
is not part of the `net_volume_change`.

@fig-coupled-faces shows both kinds of term in one column.

#figure(
  coupled-faces-figure(),
  placement: auto,
  caption: [A column of liquid under a layer of snow, with a sealed gas pocket inside it drawn aside as one extra
    node: the snow adds a two-point weight at each face, the gas node joins the cells around the pocket, and both
    are solved with the liquid.],
) <fig-coupled-faces>

*Why the system stays symmetric.* Every term of a material is $g (bold(e)_a - bold(e)_b)(bold(e)_a - bold(e)_b)^T$ for
two solved ends or $g bold(e) bold(e)^T$ for one, with $g > 0$, the same form as a connection. Eliminating a blob is
taking the Schur complement of a symmetric positive semidefinite system with a positive pivot, which is again one. The
ladder of @sec-pressure-solve keeps the faces of blocking materials (a face with two solved ends adds its weight to
the pair weight of its piece, which is made if the piece had no connection; one solved end adds it to the own weight),
leaves out the rank-one term as it does for free solids, and keeps the connections to a gas blob as reference ends.

*The joint viscous solve.* A scene with a viscous ingredient solves its equations with the joint solve of
@sec-pressure-solve instead, and there nothing is eliminated except as follows. The liquid sticks to the material and
to a free solid, so the velocity of each face of a blocking material and the motion of each free solid, its velocity
and angular velocity, are unknowns of the viscous velocity solve, and the weight $"material_face_weight"$ and the
rank-one term of the solid do not apply. The pieces see these unknowns as given velocities: a solved end of a material
face gets $-s_e ("blocked_area" dot "face_velocity" - "coverage_volume_rate")$ in its `volume_error`, with
`face_velocity` the velocity of the face, and a cell with entries of free solids gets minus its push times the change
of the solid's motion since `free_solid_motion_before_pressure`. The signs are those that give the free-solid term of
@sec-pressure in the operator. In return the viscous solve receives the impulses of the pressure, $Delta t dot
"blocked_area" (p_"low" - p_"high")$ for a face and $Delta t$ times the sum of the pushes times the pressures for a
solid, and adds $"material_face_weight" dot "face_mass" \/ "velocity_diagonal"$ to the outer diagonal for each solved
end. A sealed gas blob is kept there as one more unknown, not eliminated: a liquid face's velocity beside it answers
its end pressures through the viscous velocity solve, so no two-point weight exists. Its equation is that of
@eq:sealed-gas-row with the solved velocity in the inflow, its diagonal is $"gas_squeeze_allowance" + sum_i g_i
"connection_scale"_i$, and it starts from its carried pressure.

*What stays one step late.* The pressure of gas at an air end follows the order of step 13 of @proc-solve-pressure: a
sealed gas blob, then the pressure of the last step for a cell with tracked gas, then an enclosed resolved pocket,
then 0. So open gas, gas above a free surface that is not sealed, slivers, held blobs and cells that touch gas are
read one step late, which is harmless where the liquid dominates. *What is left out.* The material's own stiffness
against volume change is not in the solve. `ApplyInternalForce` already applies the full stress, and a squeeze
allowance for the material would count it twice, so only the inertia of the material is held here (Fang et al. [40]
hold half of the volumetric response too). Whether to add a part of it stays open.

== Solving in batches <sec-solve-in-batches>

A grid of the largest scenes does not fit in the memory of the processor that runs the step. In a run in the batched
layout (`RunMode::kBatchedWithSolvesInPieces`) the state and the geometry stay whole on the processor, and the buffers
of the solver live in CPU memory. A solve batch is a range of consecutive cell blocks with its border blocks
(@sec-cell-blocks, @sec-particle-copies), loaded to the processor to do one share of one sweep and then copied back.

*As built.* The text of this section is the design of the batched layout, the form that streams every array through
the loaded batch. The code does less. In a run on the CPU the passes compute on the whole CPU arrays and the copy
report counts only what goes through the loaded batch (Ruling 113 of the pressure module); of the public solve pieces
only the check of step 21 sweeps the batches, and the other batched passes load the batches in sweeps but compute on
the whole CPU arrays (Ruling 114). On the
GPU every batched pass returns `kRunOnCallFailed`, except the copies of the solve batches and the search for the
boundaries between two liquids (Ruling 119). The streaming described below, with its sweeps and its bytes for each
cell, is therefore the form that is deferred for the GPU.

*What stays on the processor, and what is copied.* The geometry of the first pass of the snapshot (corner and centre
distances, `CellGeometry`, `FacePieceGeometry`, the distances at curvature points, the distances of each material,
`CellEighthGeometry`, `FacePieceCentre`), the inputs of the step's solve (the velocity before pressure, the cell
arrays, the coverage, the motion map, the blocking-material faces and free-solid entries), `blob_of_cell`,
`pocket_of_cell`, rung 1 and the rungs above it with their factors, the lists of blobs, pockets, free solids and gas
blobs, `gas_pivot` and `gas_right_side` of each blob, and every block partial, group total and progress record are
whole on the processor. Every other array that has one value for each place is copied for each sweep: the
`CellEquation`s and the equation of each cell, the connections and their lists, the lists of material faces and blob
terms, the weights of rung 0, the vectors of the solve, the `volume_error`, and the working buffers of air pockets and
labels. They are streamed through the loaded batch: from the whole copy into the batch with `WriteBatchValues` and
`WriteBatchGroups`, and the blocks of its range back with `ReadBatchValues` and `ReadBatchGroups`. About 250 B for
each cell are streamed in a sweep, 16 kB for a full block of 64 cells.

*Sweeps.* A sweep loads every batch once, in order, with `LoadSolveBatch`, and reads the flag `cancel_requested`
before every load. A sweep ends where the next part needs a total that every batch contributes to. One iteration of
@eq:pressure-iteration needs four. Sweep A updates the pressure and the error with the whole direction $bold(q)$ and
makes the partial sums of the error of each sealed blob and the largest error of each block. Sweep B removes the
sealed blobs' totals, runs the weighted Jacobi pass down at rung 0, forms the error of the equations and gathers it
into rung 1. The rungs from 1 up are whole on the processor and are done between B and C. Sweep C spreads from rung 1
and runs the pass up, which gives the ladder's result $bold(z)_"raw"$, with the partials of $bold(r) dot
bold(z)_"raw"$ and, for each `kSealed` liquid blob, of its volume-weighted $bold(z)_"raw"$. Sweep D makes $bold(z)$,
$bold(d)$ and the part of $bold(q)$ from the cells, with the partials of $bold(d) dot bold(q)$ and the totals of the
pushes of each free solid and, for each gas blob, of $g_i d_i$. The step sizes $alpha$ and $rho \/ rho_"before"$ and
the stop test are computed on the processor between the sweeps. With no sealed blob there is no total to remove
between A and B, and they are one sweep: *three sweeps for each iteration, four with a sealed blob.* Before the
iterations the build of the equations takes about 5 sweeps (counts, equations, labels, relabel and classes, rung 1)
and, when a sealed blob exists, the volume correction takes 64 sweeps of two cell arrays, one for each bisection.
After them the correction of the velocity and the check take 2 sweeps, and a restart of the iteration costs 2.

@fig-solve-batches draws the sweeps of one iteration.

#figure(
  solve-batches-figure(),
  placement: auto,
  caption: [One iteration over three solve batches: sweeps A to D load every batch in turn, the rungs from 1 up sit
    on the processor between sweeps B and C, and each load writes a batch in and reads it back.],
) <fig-solve-batches>

*Sums and labels do not depend on the cut.* There are two sum rules, and both are those of step 20 of
@proc-solve-pressure. A grid-wide total is one partial for each cell block, its places in ascending order, and then
one `math::TreeSum` over the block partials in block order. A per-group total, of a blob, an air pocket, a free solid
or a sealed gas blob, is for each block its members in ascending order, and then the `math::TreeSum` over the block
partials of the group in ascending block order. A partial belongs to one block, so a cut of the grid into batches
changes neither. The labels of blobs, air pockets and gas blobs are made in three parts. Inside each loaded batch the
smallest whole-grid cell place reachable inside the batch is propagated; `JoinLabelsAcrossBatches` then joins the
labels over the border cells; one more sweep relabels. The result is the labels of one piece. The indexes of the
equations follow `ComputeExclusivePrefixSum` over the block counts, then count locally. The ladder is numbered by
block (step 18 of @proc-solve-pressure), so rung 1 is the same for every cut. The boundaries between two liquids are
found for each batch and concatenated in batch order, which is the order of face pieces.

*Free solids, sealed gas blobs, material faces.* The entries of free solids, their inverse inertias, `gas_pivot`,
`gas_right_side` and the lists stay whole. The push entries and blob terms of a cell are streamed with its equation.
The totals of pushes of each solid and of each gas blob come from the per-group rule, and $p_"gas"$ is recovered from
the per-group total of $g_i p_i$. A material face is stored with the equations of its two cells like a connection, and
the batch whose range stores its face place writes its velocity after the pressure. Those places are one contiguous
run, because the input is sorted by `face_piece_index`.

*Failures, cancel and outputs.* A sweep runs every batch and keeps the smallest failure key, as an integer minimum
over the key number, the place and the detail, so the failure reported is the failure of one piece. `SolvedArrays` and
`AirPocketArrays` are written only in the last write-back sweep, after the check has passed, so on a failure the
outputs keep their bytes.

*Iterations, copies and agreement.* The number of iterations is that of one piece, with the same preconditioner except
for the room of the direct solve, which is smaller in the batched layout. A solve streams about 250 B for each cell in
each sweep, and an iteration copies 50 to 65 kB for each block with its border. Copies are serial: they do not overlap
the work of the processor. `SolveCopyReport` counts loads, sweeps and bytes in each direction. The arithmetic is the
same for both layouts, so a batched solve normally gives the bytes of one piece and does not depend on the cut. The
test is agreement within the tolerance of the solver, because of the smaller direct solve. A batched solve with
another cut, and a repeat, give identical bytes.

*An alternative that was rejected.* Pieces that overlap, with a coarse correction inside the outer conjugate gradient
method, are what textbooks call an additive Schwarz method (Smith, Bjorstad and Gropp [43]). Here it needs two to four
times the iterations, makes the preconditioner another one and copies more for each iteration of the one-piece solve.
It is worth a new look when a measured breaking-wave solve needs more than 60 iterations in a try, when copying takes
more than 80 % of the time of solving, or when the whole rungs and their factors need more than a quarter of the
memory of the GPU.

#procedure(
  [`SolvePressure` in batches, the pressure of every cell with the solver buffers in CPU memory],
  <proc-solve-pressure-in-batches>,
  breakable: true,
  inputs: [those of @proc-solve-pressure, with the buffers in the batched layout and the plan of the solve batches.],
  outputs: [those of @proc-solve-pressure, the same bytes as a solve of one piece within the tolerance of the solver,
    and the `SolveCopyReport`.],
  fails: [the failures of @proc-solve-pressure, with the smallest failure key over all batches of a sweep. A cancel
    is read before every load. No output is written on failure.],
  ("Keep and place", [Leave the geometry of the first pass, the inputs of the solve, the labels of blobs and pockets,
    the rungs from 1 up with their factors, the lists, the block partials and the totals whole on the processor. Put
    every other array with one value for each place in CPU memory, and plan the solve batches over the blocks, each
    with its border.]),
  ("Build in sweeps", [Over about 5 sweeps count the equations of each block, form them, label blobs, pockets and gas
    blobs inside each batch, join the labels over the borders and relabel, class the blobs, and build rung 1 block by
    block. Number the equations by the prefix sum over the block counts.]),
  ("Correct the volume", [When a sealed blob exists, find its shift $lambda$ of step 17 with 64 sweeps of two cell
    arrays, one for each bisection; otherwise skip this step.]),
  ("Iterate", [Run sweeps A to D of the iteration over the batches, with the rungs from 1 up between B and C and the
    step sizes and the stop test on the processor between sweeps: three sweeps for each iteration, four with a sealed
    blob. Read the progress and the flag `cancel_requested` as in step 19.]),
  ("Correct and check", [In 2 sweeps correct the velocity of each face piece and form the `volume_error`, then test
    the check of step 21; when it fails, restart from the true error for 2 sweeps more.]),
  ("Write back", [Only after the check has passed, in the last write-back sweep, write `SolvedArrays` and
    `AirPocketArrays`, with the velocity of each material face from the batch that stores its face place, and report the
    loads, sweeps and bytes in each direction in the `SolveCopyReport`.]),
)

= Viscosity: drag and pressure in one solve <sec-viscosity>

Syrup resists being deformed. Two neighbouring parts of it that move differently drag on each other until they move
together, and a liquid that only pressure pushes has no such drag. This part of the paper says how the drag is
measured on the grid, what each measurement weighs, and how solids and the liquid surface enter. The drag is solved
together with the pressure, as Larionov, Batty and Bridson [9] do: at a liquid surface, and between two liquids of
different viscosity, the drag and the pressure balance each other, so neither can be found first. A scene with a
viscous ingredient runs this joint solve instead of `SolvePressure`. @sec-viscosity-rate-points says where the
measurements sit and what they weigh, @sec-viscosity-solids what they read beside a solid, and
@sec-viscosity-surface what changes at the liquid surface and between two liquids. @sec-viscosity-solve then gives the
two loops of the joint solve, @sec-viscosity-coupled the blocking materials, free solids and sealed gas it also holds,
@sec-viscosity-exclusions what it does not yet do, and @sec-viscosity-advice when the viscosity of a liquid is too
small to see.

*Why the whole deformation rate.* The drag cannot be a smoothing of each velocity part on its own. Take a liquid that
turns as one body, $bold(u) = omega (-y, x, 0)$. Every part of it moves, but nothing is stretched or sheared, so
there must be no drag. Three separate smoothings of $u_x$, $u_y$ and $u_z$ would damp this turn. What the drag
depends on is the symmetric part of the velocity gradient, the deformation rate:

$ D_(a a) = (partial u_a) / (partial x_a), quad
  D_(a b) = 1 / 2 ((partial u_a) / (partial x_b) + (partial u_b) / (partial x_a)), $ <eq:deformation-rate>

in 1/s, with $a$ and $b$ two different axes. The first is the stretch along axis $a$, the second the shear between
two axes. For the turn above, $D_(x y) = (-omega + omega) \/ 2 = 0$, and so are the others: a turn loses nothing. The
antisymmetric part of the gradient, the turn itself, never enters.

*The equations.* The power that a liquid of viscosity $mu$ loses to drag in a volume $V$ is $2 mu V$ times the sum of
the squares of all entries of $D$. Of the nine entries, three are stretches and the six off the diagonal are three
shears, each counted twice. So the power is the sum over measurements: each stretch has the weight $W = 2 mu V$, in
kg m²/s, each shear $W = 4 mu V$, and a measurement with the rate $r$ loses $W r^2$. A *rate point* is one such
measurement: a stretch or a shear at one place, written as a sum over face velocities,

$ r_s = sum_f c_(s f) u_f + g_s, $

with $c_(s f)$ in 1/m the coefficient of face $f$ and $g_s$ in 1/s the part of the rate that known velocities fix:
`rate_from_solids`. Written for all faces, $bold(r) = E bold(u) + bold(g)$, and the power lost is $sum_s W_s r_s^2$,
never negative, and 0 for any rigid motion because every $r_s$ is then 0. The drag force on the faces is the push of
this energy, $-E^T W (E bold(u) + bold(g))$. Taken at the velocity at the end of the step (backward Euler, so that the
step is stable for any $Delta t$), and joined to the pressure of @sec-pressure, it gives the two equations

$ (M + Delta t thin E^T W E) bold(u) = M bold(u)_"before" + \
  Delta t thin A (p_"low" - p_"high") + \
  Delta t thin A p_"given" - Delta t thin E^T W bold(g), \
  D bold(u) + b = C (p - p_"carried"). $ <eq:viscosity-equations>

The first is a balance of momentum, in kg m/s, at every solved face. $M$ is the diagonal of the `face_inertia` of each
face, $bold(u)_"before"$ the `velocity_before_pressure`, $A$ the open area of the face, and $p_"low" - p_"high"$ the
difference of the pressures of its two ends. $p_"given"$ is what the pressure difference gets from outside the solve:
the `reference_pressure` of an air end and the jump of surface tension (@sec-pressure). The second is the balance of
volumes of @eq:pressure: $D bold(u)$ plus the `solid_volume_rate` is the `flow_imbalance` of the new velocity, and $b$
adds the `added_volume_rate`; with $C$ the `squeeze_allowance`, the equation is the `volume_error = 0` of
@sec-pressure. Nothing in the second equation knows of viscosity, and nothing in the first knows how the pressure is
found; the solve of both is the business of the joint solve.

== Where the rate points sit <sec-viscosity-rate-points>

Every cell with liquid in it has three stretch points, one for each axis, at its centre, and a liquid quarter for each
of the four edges of each of the three axis pairs, twelve in all, which go to shear points. A rate point has one of
three kinds: `kStretch` for a *stretch point*, `kEdgeShear` for an *edge shear point* at a cell edge that cells of one
size share, and `kFittedShear` for a *fitted shear point* at a cell centre, found from a local fit. The steps below
are those of @proc-build-rate-points. @fig-viscosity-rate-points draws one cell with its stretch points, its
edge shear points and the liquid quarters.

#figure(
  viscosity-rate-points-figure(),
  placement: auto,
  caption: [An edge shear point at a corner reads the four faces around the corner and weighs the four liquid quarters
    that meet there, one from each cell; the stretch points at the centre read the two sides of the cell along their
    axis.],
) <fig-viscosity-rate-points>

*The viscosity of a cell.* Each cell with `filled_volume` above 0 has the viscosity of its mixture: the mean of the
viscosities of its ingredients, weighted by the share of its liquid that each ingredient holds
(`ingredient_volume / current_volume`), in Pa s. A cell that holds liquid but no volume of an ingredient (it has no
particle liquid) takes the viscosity of the touching cell with volume that has the lowest `CellId`, and 0 when none
touches it.

*Stretch points.* A stretch point reads the two sides of the cell along its axis, up to four face pieces on a side
where the cell is bigger than its neighbours. The coefficient of a face piece is $plus.minus "open_area" \/
"open_volume"$ in 1/m, with $+$ on the high side. The divisor is the open volume of the cell, the part that no solid
blocks, so a cell crossed by the liquid surface or by a solid keeps the exact derivative; on a full cell of width $h$
it is $h^2 \/ h^3 = 1 \/ h$. The weight is $2 mu V$ with the cell's viscosity and its `filled_volume`. A solid that
moves through the blocked area of a piece adds $plus.minus "solid_volume_rate" \/ "open_volume"$ to
`rate_from_solids`, with the `solid_volume_rate` of the very face piece that the `flow_imbalance` adds; so a liquid at
rest beside a moving solid shows no stretch that the pressure does not see.

The two parts agree in a fixed sign, which a test checks. The `flow_imbalance` of @eq:flow-imbalance is inflow minus
outflow, and the stretch of a cell is outflow minus inflow, divided by its volume. In every cell with an equation,

$ "flow_imbalance" = - "open_volume" dot (r_x + r_y + r_z), $ <eq:stretch-invariant>

with the three stretch rates $r_x$, $r_y$, $r_z$ including their `rate_from_solids`, and with no squeeze term. Take one
cell with a flow of 1 m/s into its low side through an open area of 1 m² and nothing out of its high side. Its
`flow_imbalance` is $+1$ m³/s, and its stretch rate along that axis is $(0 - 1) \/ "open_volume"$: the sign of the
invariant is the minus.

*Shear points.* Each cell, each pair of axes (XY, XZ, YZ) and each of the four edges of that pair give one *liquid
quarter*, the two cell eighths at the edge. An edge is shared by four cells, found by `FindCellsAroundEdge`, and
their four quarters are what an edge shear point weighs. Which kind of point a quarter gets is decided by the cells
around its edge:

An *edge shear point* is made when the cells around the edge have one size and no cell at the edge is crossed by a
solid (@sec-viscosity-solids). It is built once, by the touching cell with the lowest `CellId`. Its weight is $4 mu V$
with $V$ the volume of the four liquid quarters and $mu$ their volume-weighted harmonic mean, so that

$ W = 4 V^2 / (sum_i V_i \/ mu_i), $

summed over the quarters that hold liquid; it is 0 when one of them has no viscosity. The mean is harmonic because
layers of liquid in series carry the same shear stress, so their rates add and their viscosities combine as
resistances do (Batty and Bridson [8] weigh by volume in the same way). A zero weight gives no rate point. Otherwise
the liquid quarters must connect through open faces, or the build fails with `kLiquidAtEdgeNotConnected`. The shear is
the mean of two derivatives, $partial u_a \/ partial x_b$ and $partial u_b \/ partial x_a$, and each is the
difference of a pair of faces that lie one cell width $h$ apart across the edge, so the four faces have the
coefficients $minus.plus 0.5 \/ h$ (the factor 0.5 is the one half of @eq:deformation-rate). A face of a pair that
cannot be read is replaced as @sec-viscosity-solids and @sec-viscosity-surface say.

A *fitted shear point* is made for a quarter where the cells around the edge differ in size, or where a cell at the
edge is crossed by a solid. The quarter joins the fitted shear point of its cell for that axis pair, whose weight is
$4 mu V$ with $mu$ the cell's viscosity and $V$ the liquid volume of the quarters that joined. The point reads the
velocity near the centre of its cell by a linear fit, and the fit is that of the nearby faces of @sec-nearby-faces:
the faces `FindNearbyFaces` lists at the cell centre, each at its `liquid_covered_open_centre`. Of these candidates
four are chosen, so that the linear change of velocity through them is exact. The candidates are put in order of their
squared offset from the centre, in cell widths squared, ties by the lower `FacePlaceIndex`, and a solid point after
every face of the same key. The first is the base. The second is the first whose squared distance from the base is at
least $10^(-4)$. The third is the first whose squared cross product with the second's offset (both offsets taken from
the base) is at least $10^(-4)$. The fourth is the first whose triple product with those two offsets is at least
$10^(-4)$ in size. When no four exist the build fails with `kTooFewNearbyFaces`. The fit gives the change of each face
velocity along each axis with four coefficients, and the rate point is half the sum of the two derivatives of the
pair, as in @eq:deformation-rate. A fitted shear point reads one list of faces by index; it never builds an array of
all the positions it may read.

@fig-viscosity-size-change shows a big cell beside two small cells: the quarters at corners where the sizes meet join
the fitted points, the others keep their edge points, and the fit of the big cell picks its four face positions.

#figure(
  viscosity-size-change-figure(),
  placement: auto,
  caption: [Where the sizes meet, the liquid quarters join the fitted shear point of their cell (orange); where four
    cells have one size, they keep an edge shear point (blue). The fit of the big cell picks four faces in the order of
    their distance from its centre: 1 to 3 are drawn; the fourth lies off the plane.],
) <fig-viscosity-size-change>

*Order.* The rate points are put in the order of the cell block of their cell, then the ascending `CellId`, then
the kind, then the axis pair, then the quarter (0 to 3), and they are kept grouped by block, with a begin offset for
each block. The order is built as a count for each cell, an exclusive prefix sum, and a write, so no step depends on
timing (@sec-stable-order). Inside one rate point the coefficients are in the order of the `FacePlaceIndex`. Each
stored coefficient is $sqrt(Delta t dot W) c$: the operator $E^T W E$ is then the product of a matrix with its own
transpose, so it is symmetric, and its diagonal and its use read the same numbers. A second list, the *list by face*,
holds for each face the pairs of a rate point index and a coefficient, ordered by the rate point index. Applying the
operator is then two gathers, one over the faces of each rate point and one over the rate points of each face, with
no sum across threads and so no floating-point atomic.
@fig-viscosity-two-passes draws the two gathers.

#figure(
  viscosity-two-passes-figure(),
  placement: auto,
  caption: [In an example, the operator is two gathers over the same links: each rate point sums its faces, then each
    face sums its rate points, both in a fixed order (the small numbers), so no sum is shared between threads.],
) <fig-viscosity-two-passes>

*The check.* Faces that are given are not solved. Their velocity times their coefficient moves into
`rate_from_solids` and their stored coefficient becomes 0. In a shear point the given faces are the solid-flow faces
of @sec-viscosity-solids, at their solid flow. In a stretch point a face piece whose `face_inertia` is 0 is given at its
`velocity_before_pressure`: these are the air faces of a surface cell whose centre lies in air
(@sec-viscosity-surface); a closed piece has the coefficient 0. A last test finds every weight, coefficient and
`rate_from_solids` finite, or the build fails with `kNotFinite`.

#procedure(
  [`BuildRatePoints`, the rate points of one try],
  <proc-build-rate-points>,
  breakable: true,
  inputs: [the geometry of the try (`GeometrySnapshot`), the amounts of liquid ingredient in each cell, the solids
    with their slip lengths, the `face_inertia` and the `velocity_before_pressure` of every face, and the step
    duration.],
  outputs: [the rate points of the try in the order of step 4, their coefficients, the list by face, the viscosity of
    each cell, and the buffers' mark set to the try of the geometry.],
  fails: [`kWrongStageOrder` or `kWrongGridVersion` for inputs of another try or grid; `kLiquidAtEdgeNotConnected`,
    `kTooFewNearbyFaces`, `kNoFacePairForShear` and `kNotFinite` as above; `kBuffersTooSmall` for a
    buffer that is too small; `kBadInput` for a bad input.],
  ([Cell viscosity], [For every cell with `filled_volume` above 0, take the mixture viscosity of its ingredients by
    their share of the cell's liquid. A cell with liquid and no ingredient volume takes the viscosity of the touching
    cell with volume and the lowest `CellId`, or 0.]),
  ([Stretch points], [For every cell with `filled_volume` above 0, make a stretch point for each axis from its
    face pieces, with the coefficient open area over open volume, the high side positive. Add the flow of the blocked
    area to `rate_from_solids`. Give it the weight 2 times the viscosity times the `filled_volume`. A surface cell
    whose centre lies in air keeps its stretch points.]),
  ([Shear points], [For every cell, axis pair and edge, take the cell's liquid quarter and the cells around the
    edge. Make an edge shear point when they have one size and none is crossed by a solid, with the harmonic weight
    and the face pairs of @sec-viscosity-solids and @sec-viscosity-surface. Otherwise let the quarter join the cell's
    fitted shear point, with four chosen face positions and at most one solid point.]),
  ([Order], [Sort the rate points by block, `CellId`, kind, axis pair and quarter, keeping the coefficients of each by
    `FacePlaceIndex`. Store the factor $sqrt(Delta t dot W)$ times each coefficient and make the list by face.]),
  ([Check], [Move the velocity times the coefficient of every given face into `rate_from_solids`, with the stored
    coefficient 0, and test that every weight, coefficient and `rate_from_solids` is finite.]),
)

== Solids <sec-viscosity-solids>

A viscous liquid sticks to a solid: the liquid touching the solid moves with it, and the drag between that liquid and
the rest is a shear. The solid is therefore a source of known velocities for the rate points beside it. A solid may
instead let the liquid slip along its surface by a *slip length*, a length in m beyond the surface at which the
velocity of the liquid would match the solid's (the Navier condition [45], a stress of $mu \/ lambda$ times the slip
speed). A slip length of 0 is sticking, and $+infinity$ is a free slip, with no shear force at all.
Each solid has one slip length, `solid_slip_length` in m; the domain box is one solid with one value for all its closed
sides, and a side that needs another value is its own fixed solid with its own entry. Free solids and blocking
materials always stick, and their velocities are unknowns of the joint solve (@sec-viscosity-coupled).

*A cell crossed by a solid.* A cell is *crossed by a solid* when the share of its volume that is open,
`open_volume / cell_volume`, or the share of the open area of one of its face pieces, lies strictly between
`kSolidPlaneTolerance` and $1 - $`kSolidPlaneTolerance`, with `kSolidPlaneTolerance` $= 10^(-9)$. The test reads the
pressure geometry only, so pressure and viscosity see the same solids. A tilted or round solid crosses the cells it
passes through, and so does a flat solid that lies parallel to the cell faces but not on their planes. A plane within
`kSolidPlaneTolerance` times the cell width of a cell face plane lies on it and crosses no cell.

*Which faces a point reads: closed, read, missing.* A face piece is *closed* when its open area is at most
`kSolidPlaneTolerance` times its area. A face of a pair that an edge shear point wants is a *read face* when it is
solved (its `face_inertia` is above 0 and it is not closed) or when it is a *solid-flow face*: a closed face piece
whose ends are `kLiquidToSolid` and whose centre lies within `kSolidPlaneTolerance` times the cell width of the surface
of a fixed solid, a driven solid, or the domain box. A solid-flow face is given at the flow of the solid through it,
`solid_volume_rate` divided by its area, which is the one value that the pressure takes for the velocity of a closed
face. A face is a *missing face* by the first of these tests that holds, in this order:

(m1) it has no face place, beyond the grid; (m2) it is a near material face, a blocking material whose face velocity is
an unknown of the joint solve; (m3) its centre lies in or on a free solid, within `kSolidPlaneTolerance` times the
cell width of its surface; (m4) it is not read, that is closed or with `face_inertia` 0 and not a solid-flow face (in
air with no liquid at either end, or inside a fixed or driven solid).

If one face of a pair is missing, a near material face (m2) takes the material's surface on the face plane between the
pair, at the distance $h \/ 2$ from the read face: the coefficients are $minus.plus 1 \/ h$ on the read face and
$plus.minus 1 \/ h$ on the unknown velocity of the material's face (@sec-viscosity-coupled). A face missing by (m1),
(m3) or (m4) takes rule (a) and then rule (b) (@sec-viscosity-surface). If both faces are missing, rule (b) applies.

*Rule (a): a solid on the face plane.* Let $P$ be the read face of the pair, $F$ the missing face, $h$ the distance of
the pair (the cell width) and $Q$ the middle of $P$ and $F$, a point of the plane between them. No cell at the edge is
crossed by a solid, so a solid that the pair meets has a face on that plane. The candidates are the faces of the solids
whose axes are the world axes up to quarter turns (boxes, also free boxes, flat solids, plates, the closed sides of the
domain box, and the two flat ends of a cylinder whose axis is a world axis), each from its pose and `half_size`. A face
counts when it is perpendicular to the axis of the pair, its out-of-solid normal points from $F$ toward $P$, its plane
lies within `kSolidPlaneTolerance` times $h$ of $Q$, and $Q$ lies within its extent on the two other axes, each extent
widened by the same tolerance (for a cylinder end: within the radius plus the tolerance of the axis). The round side
of a cylinder is no candidate: a cell beside it is crossed and gets fitted points. The lower solid index wins a tie.
When no face counts, rule (b) applies.

The solid's surface is at the distance $d = h \/ 2$ from $P$, always. The coefficient on $P$ is $ minus.plus thin 0.5
/ sqrt(d (d + lambda)), $ <eq:slip-coefficient> with $lambda$ the slip length of the solid; and, for a fixed or driven
solid or the domain box, the velocity $v$ of the solid at $Q$ times the opposite coefficient goes to
`rate_from_solids` (the velocity of a free solid at $Q$ is the unknown $R bold(xi)$ of @sec-viscosity-coupled). For a
solid that sticks, $lambda = 0$ and the coefficient is $0.5 \/ d = 1 \/ h$: with $h = 0.01$ m, $u_P = 0.2$ m/s and
$v = 0$ the rate is $(u_P - v) \/ h = 20$ 1/s, which is half of the velocity change over the distance $d = 0.005$ m, as
@eq:deformation-rate wants.

*Why the root.* The weight of the point holds the liquid volume $V = A d$ between $P$ and the surface, with $A$ the area
of the surface that the point stands for. A point with the coefficient $c$ on $P$ and $-c$ on the solid has the rate
$c (u_P - v)$, so its force on $P$ is $W c^2 (u_P - v)$. With $W = 4 mu V$ and @eq:slip-coefficient,
$ W c^2 = 4 mu A d dot 0.25 / (d (d + lambda)) = (mu A) / (d + lambda), $
so the force is $mu A (u_P - v) \/ (d + lambda)$: the stress of the straight profile through $P$ and a solid surface
that lies $lambda$ farther away, which is the slip length (the surface displaced by $lambda$). The power lost, $W c^2
(u_P - v)^2 = mu A (u_P - v)^2 \/ (d + lambda)$, is exactly the sum of two parts. With $s = (u_P - v) \/ (d + lambda)$,
the bulk liquid between $P$ and the surface loses $mu A d s^2$, and the slip, with the stress $(mu \/ lambda) (lambda
s)$ on the speed $lambda s$, loses $(mu \/ lambda) A (lambda s)^2$; their sum is $mu A s^2 (d + lambda)$. The simpler
coefficient $0.5 \/ (d + lambda)$, which is the rate of the profile, gives the force $mu A d (u_P - v) \/ (d +
lambda)^2$, low by the factor $d \/ (d + lambda)$: it acts as a slip length $2 lambda + lambda^2 \/ d$, and a $lambda$
of one cell width acts as four. So the stored rate at a slipping solid is an energy measure and not the shear rate;
the two agree at $lambda = 0$. For $lambda = +infinity$ the coefficient is exactly 0 (in IEEE arithmetic the root of
infinity is infinity, and $d = h \/ 2 > 0$), the point reads nothing from the solid, and the liquid slides freely.
The term is a positive boundary term of the power $sum W r^2$, so the operator stays symmetric and positive definite.

*A solid across cells: the fitted point and its solid point.* A cell crossed by a solid gets fitted shear points, and
the solid enters the fit as one more position with a known velocity, the *solid point*, besides at most 216 faces. The
faces of the fit are the faces that are read (solved faces and solid-flow faces; a missing face never enters). The
solid of the solid point is the nearest solid of finite slip length seen from the centre of the solid surface that the
liquid in the cell touches, `liquid_covered_solid_centre`, within one cell width of it; a cell with no
`liquid_covered_area` above 0 looks; a cell with none gets no solid point. No such solid, or only solids of slip
length $+infinity$ near, give no solid point and no stick term, and the fit uses faces only. The point is the surface
point of that solid, moved by $lambda$ farther into the solid along its normal, with the solid's velocity at the
surface point, except along the normal when the surface point lies on a blocked face piece of the cell across that
normal: there the velocity along the normal is the piece's solid flow (its `solid_volume_rate` over its blocked area),
so a face given at a profile on a closed side gives the fit the flow it gives the pressure stages. It is sorted
among the candidates by its surface point before the move, so that a large slip length does not push it out of the four
chosen positions; the fit and its tests read the moved point. The centre of the covered surface is not used for the
point itself, because in an edge or a corner cell it lies off every solid. The fit with a finite slip length is first
order, and its force is not the exact one above. The known velocities of the fit go to `rate_from_solids`; the velocity
of a free solid at the solid point is the unknown $R bold(xi)$ of @sec-viscosity-coupled.

== The liquid surface and other materials <sec-viscosity-surface>

Rate point weights use liquid volume, so air carries no drag, and the surface of the liquid is free of viscous force
without any extra equation. The pressure equations hold the pressure of the air and the jump of surface tension there,
and solving both together is what gives the complete condition at the surface: the drag plus the pressure equals the
outside pressure (Batty and Bridson [8]; the open areas are those of the pressure, as in Batty, Bertails and Bridson
[21]). No term of viscosity is stored in the jump between two liquids (`MaterialBoundary` has none).

*A surface cell whose centre is in air.* A cell can hold liquid below its centre while the centre itself is in air. It
is `kAir`, with `filled_volume` above 0 and no equation of its own in the pressure. It keeps its three stretch points,
so the liquid in it keeps its drag. Its face pieces that lie in air have `face_inertia` 0 and are given at their
`velocity_before_pressure` (step 5 of @proc-build-rate-points). @eq:stretch-invariant is a statement about cells with
an equation, so it does not apply to such a cell.

*Rule (b): the surface beyond.* At a missing face with no solid to give rule (a), the edge shear point takes the
nearest face pair that shares an open connection with the edge, the smallest squared offset first and ties by the
lower `FacePlaceIndex`, with both faces read. When no such pair exists the build fails with `kNoFacePairForShear`.
Nothing is read from the air beyond the surface, so the surface adds no shear.

*Between two liquids and in a mixture.* The weight of an edge point between two viscosities is the volume-weighted
harmonic mean above, and the stretch weights differ from cell to cell. A cell with several ingredients has the mean
viscosity of its liquid. A liquid ingredient is viscous exactly when its viscosity is above 0, and the step decides
this once for the run. Snow has no viscosity and answers deformation through the internal force; a blocking material
enters the solve through its face masses (@sec-coupled-solve). Gas has no viscosity: gas marker sets are not passed to
the cell amounts, so gas never enters the viscosity of a cell, and a sealed gas blob next to the liquid is an unknown
of the joint solve. Fixed and driven solids give known velocities (@sec-viscosity-solids).

== The two loops <sec-viscosity-solve>

The two equations of @eq:viscosity-equations are solved by two loops, one inside the other. The *inner loop* finds the
velocity for a pressure that is given. With the pressure fixed, the first equation is a linear system
$K bold(u) = bold(f)$ with $K = M + Delta t thin E^T W E$. It is symmetric and positive definite on the solved faces,
since $M$ is positive and $E^T W E$ is a sum of positive weights times squares. The inner loop solves it by the
conjugate gradient method of @sec-pressure-solve, helped only by the diagonal of $K$: the `face_inertia` of a face plus
the sum of the squares of its stored coefficients. The unknowns are the velocities $bold(u)$ of the solved faces, the
velocities $bold(w)$ of the near material faces and the six numbers $bold(xi)$ of each free solid
(@sec-viscosity-coupled). A near face is scaled like a face, by its face mass plus the squares of its stored
coefficients. A free solid is scaled by the inverse of its whole $6 times 6$ block of $K$, its mass block plus the sum,
over the rate points that store it, of $R_p R_p^T$ ($R_p$ the six stored coefficients of the point), factored once
by Cholesky: the stick at a point off the solid's origin couples its force and its torque, so the diagonal of the block
would leave that coupling to the iteration. The mass block comes from the caller, so it is checked to be symmetric and
positive definite. One use of $K$ is two gathers over the lists of
@sec-viscosity-rate-points. The *point pass* gives each rate point its rate, the sum of its stored coefficients times
the velocities of its faces, in face order. The *face pass* gives each face its `face_inertia` times its velocity plus,
over the rate points of its list in rate point order, the stored coefficient times the rate of the point. No thread adds
into the output of another, so no floating-point atomic is used. Every dot product is one partial sum for each cell
block and then `math::TreeSum` over the blocks in block order (@sec-fixed-order-sums); the near face part and the free
solid part, each by `math::TreeSum`, are added to it once, in that order. The inner loop stops when the
largest error is at most `velocity_solve.tolerance` (1e-10) times the largest entry of the momentum; it then recomputes
the true error from the operator and accepts only if that also passes, else it goes on with a fresh direction. It fails
with `kVelocitySolveDidNotConverge` when its iterations are used up (256 by default).

The *outer loop* finds the pressure. The velocity is a function of the pressure through the inner loop,
$bold(u) = K^(-1) (bold(f)_0 - Delta t thin D^T p)$, where $bold(f)_0$ is the part of the momentum that the pressure
does not give and $-D^T p$ is the push of the pressures on the faces, $A (p_"low" - p_"high")$ (the operator $D$ counts
inflow minus outflow, hence the minus). The second equation of @eq:viscosity-equations then reads
$(Delta t thin D K^(-1) D^T + C) p = D K^(-1) bold(f)_0 + b + C p_"carried"$ for the pressure alone. The operator on
the left is symmetric and positive semidefinite, but it is never formed: one use of it is one inner solve. Pressure's
ladder (@sec-pressure-solve) is for the cell equations alone, and no ladder is built here. The outer loop corrects the
pressure by the diagonal direction: the volume error of a cell divided by the diagonal of its pressure equation. That
diagonal is the `own_weight` of pressure with each connection scaled by $"connection_scale" =
"face_inertia" \/ "velocity_diagonal"$, because thick liquid moves less for the same pressure difference. It is the
only use of a `connection_scale` in this solve. Each outer iteration costs two inner solves, one for the candidate and
one for the direction, so the number of outer iterations is what decides the cost of a scene; every scene of the tests
prints its outer and inner counts, so that a better direction can be chosen on them later.

*The response is measured.* The correction does not assume how the velocity answers a change of pressure. It solves
the velocity for the direction itself, with no base momentum, and takes the `flow_imbalance` of that velocity, with
the given terms left out, as the response of the direction. The response is made orthogonal to the responses kept before
it, in the order they were kept, with the direction taking the same combination so that the pair stays one pair; both
are then divided by the norm of the response, and the pressure goes down by the dot product of the volume error with the
response, times the direction. The pair is kept. When `kept_response_count` pairs are held (32 by default), all are
dropped. A response of norm 0 or not finite, or `max_pressure_iterations` (256) outer iterations without acceptance,
fails with `kPressureSolveDidNotConverge`. The measurement is needed because the inner loop is only as exact as its
tolerance.

*One limit for both loops.* The pressure that comes out is judged by the check of @sec-pressure-solve: in every cell
$|"volume_error"| <= "max_volume_error_rate" dot "filled_volume"$ (@eq:volume-error-limit), and where a jump is present
also the `jump_error_fraction` of the norm of the right side. There is no second limit that depends on the starting
volume error. The pressure starts from the `ComputeStartPressure` of pressure, and no extra solve at zero pressure is
made to measure the start.

*Writing the outputs, and the cancel.* The outputs are written once, at the end: the offset of each sealed blob, the
accepted velocity (a given face keeps its `velocity_before_pressure`), the pressure and the values of the coupled
terms of @sec-viscosity-coupled go into `pressure::SolvedArrays` and the arrays beside it, and `step_try` of the solved
arrays is set to the try of the equations. The power lost to viscosity, $sum_s W_s r_s^2$ at the accepted velocity, is
one partial for each cell block and then `math::TreeSum` in block order. Every failure on the CPU leaves every output as
it was, and the mark of the solved arrays stays 0; after `kRunOnCallFailed` from a failed GPU call the arrays are
unspecified. The flag `cancel_requested` is read before each inner solve; when it is set the solve stops with
`kCancelled`. The step duration has no limit from viscosity, because the velocity equation is implicit for any
$Delta t$.

#procedure(
  [`SolveViscosityAndPressure`, the joint solve of one try],
  <proc-solve-viscosity-and-pressure>,
  breakable: true,
  inputs: [the rate points of @proc-build-rate-points, the `PressureEquations` and the `GeometrySnapshot` of the same
    try, the `velocity_before_pressure`, the `carried_pressure`, the step duration, the `ViscositySettings`, and the
    flag `cancel_requested`.],
  outputs: [the pressure and the velocity of every face in `pressure::SolvedArrays`, the values of the coupled terms,
    the power lost to viscosity, and `step_try` set to the try of the equations.],
  fails: [a bad input (`kBadInput`); an input of another try, grid or stage (`kWrongStageOrder`, `kWrongGridVersion`); a
    value that is not finite or a curvature that is not positive (`kNotFinite`); the errors of the build of the rate
    points (`kTooFewNearbyFaces` and the others of @proc-build-rate-points); the inner loop out of iterations
    (`kVelocitySolveDidNotConverge`, step 9), the outer loop out of iterations or without a usable direction
    (`kPressureSolveDidNotConverge`, step 11); a cancel (`kCancelled`); a failed GPU call, an internal fault or no
    memory (`kRunOnCallFailed`, `kInternalFault`, `kOutOfMemory`); and the failures of the pressure pieces it calls,
    mapped one to one. On failure the mark stays 0, and no output is written, except that a failed copy or read on
    the GPU (`kRunOnCallFailed`, `kOutOfMemory`) can leave the pressure, the velocity and some coupling outputs
    written.],
  ("6", [Diagonals], [Set the `velocity_diagonal` of each face to its `face_inertia` plus the sum of the squares of its
    stored coefficients. Set the pressure diagonal of each cell by `pressure::ComputeOwnWeight` with
    $"connection_scale" = "face_inertia" \/ "velocity_diagonal"$. No ladder is built.]),
  ("7", [Base momentum], [For each solved face take its `face_inertia` times its `velocity_before_pressure`, plus the
    given part of the push of the pressures (`pressure::ComputePressurePush` at zero pressure with the given terms
    included: the reference pressures of air ends, surface tension and jumps), minus the sum over its rate points of
    the stored coefficient times $sqrt(Delta t dot W)$ times `rate_from_solids`.]),
  ("8", [Start pressure], [Take the start pressure from `pressure::ComputeStartPressure`.]),
  ("9", [Inner loop], [For a trial pressure, take the momentum as the base (left out for a search direction) plus the
    push of the trial pressure with the given terms left out. Solve the velocity by conjugate gradients with the
    diagonal, one use of the operator being the point pass and the face pass. Stop when the largest error is at most
    `velocity_solve.tolerance` (1e-10) times the largest momentum entry, recompute the true error and accept only if it
    passes too. Fail with `kNotFinite` when a curvature is not positive, and with `kVelocitySolveDidNotConverge` when
    the iterations are used up.]),
  ("10", [Check], [Form the `volume_error` of the candidate with the given terms included and accept by the rule of
    @eq:volume-error-limit with `max_volume_error_rate` and `jump_error_fraction`, the one limit of
    `pressure::CheckFlowImbalance` that the solve of pressure also uses. When accepted, go to step 12.]),
  ("11", [Outer loop], [Take the direction as the volume error over the pressure diagonal, remove the mean of each
    sealed blob (`pressure::ApplyZeroMeanToSealedBlobs`; no cell is pinned), and solve the velocity of the direction
    with no base momentum. Take the response as its `flow_imbalance` with the given terms left out, make it orthogonal
    to the kept responses in the order they were kept (the direction takes the same combination), divide both by the
    norm of the response, and lower the pressure by the dot product of the volume error with the response, times the
    direction. The direction and that dot product read the volume error less each `kSealed` cell's share of its
    blob's error (`pressure::ComputeErrorLessSealedShare`, as the solve of pressure does), so that a sealed blob with a
    volume error no pressure can remove still lets the loop end; the check of step 10 reads the raw error. Keep the
    pair, and drop all pairs when `kept_response_count` are held. A response of norm 0 or not finite, or
    `max_pressure_iterations` iterations, fail with `kPressureSolveDidNotConverge`. Go back to step 9.]),
  ("12", [Write], [Apply `pressure::ApplyPressureOffset`. Copy the accepted velocity and the pressure into
    `pressure::SolvedArrays`, the values of the coupled terms into their spans, and the push of the viscous drag on
    every solid (@sec-viscosity-coupled). Set the power lost to viscosity from one partial for each cell block, then
    `math::TreeSum`. Last, set `step_try` to the try of the equations.]),
  closing: [Steps 6 to 12 are the joint part of the solve; steps 1 to 5 of @proc-build-rate-points are its operator
    part, called for every use of $K$. The loops follow Larionov, Batty and Bridson [9], with the diagonal direction
    of this build in place of a multigrid correction.],
)

The solve in batches, which holds only some cell blocks in memory at a time, is deferred. Pressure's batched passes on
the GPU do not exist yet, and a batched solve on the CPU alone serves no memory limit. Until it is built,
`BuildViscosityBuffers` fails with `kSolveInBatchesNotSupported` when `max_loaded_blocks` is above 0, and a viscous
scene must fit in one piece. The rate points are kept in the order of block, and every sum is a partial for each block
and then `math::TreeSum`, so the batched form will give the same bytes when it is built.

== Blocking materials, free solids and sealed gas in the joint solve <sec-viscosity-coupled>

The equations may also hold the faces of blocking materials, the six motions of each free solid and the sealed gas
blobs that @sec-coupled-solve puts into the solve of pressure. There each unknown that has no viscous term of its own
is eliminated exactly. Here the liquid sticks to the material and to a free solid, so the velocity of the material's
face and the motion of the solid enter the rate points, and they cannot be eliminated. The terms are stated first and
derived from the continuous equations after the paragraph on solvability. The same terms are written out by hand as
small dense matrices for a scene of eight cells (`testing/coupled_terms_reference.h`: one sealed gas blob, one near
material face and one free solid), and the sparse code is compared with them.

*The unknowns.* Besides the velocities $bold(u)$ of the liquid faces, the unknowns are one velocity $w$ for each *near
material face* and six numbers $bold(xi)$ for each free solid. A near material face of a blocking material set is a
face piece with a `face_mass` whose centre lies within `kFitReach` (1.5) cell widths of the centre of a cell with
`filled_volume` above 0: every face that a liquid rate point can read. The rest of the material keeps its velocity from
the contact of this step, and the drag reaches it in the next step through its internal force. The six numbers of a free
solid are its velocity $V$ and its angular velocity $Omega$ about its origin at the start of the step. With $bold(x) =
(bold(u), bold(w), bold(xi))$ and $bold(z) = (bold(p), bold(q))$ the pressures of the cells and of the gas blobs, the
equations are

$ (M + Delta t thin E^T W E) bold(x) = M bold(x)_"before" - \
  Delta t thin E^T W bold(g) - Delta t thin D^T bold(z), \
  D bold(x) + b = C (bold(z) - bold(z)_"carried"), $ <eq:viscosity-coupled>

with $M = op("diag")("face_inertia", "face_mass", M_"solid")$ and $M_"solid" = mat(m I_3, 0; 0, I_"start")$ for a
solid of mass $m$ and inertia tensor $I_"start"$ at the start of the step. The rate points read all three kinds of
unknown, $E = [E_u thin E_w thin E_xi thin R]$, where $R$ is the velocity of a solid at a point: for an axis $a$ and a
point $y$ of the solid it is $bold(e)_a dot V + ((y - "origin") times bold(e)_a) dot Omega$. The flow equations read
them too, $D = [D_u thin D_w thin D_xi]$: the open areas on the liquid faces, the blocked areas $A_k$ on the material
faces and the pushes of the cells on the solids. The velocity $w_"before"$ of a material face already holds its
internal force, since `ApplyForces` ran first, so nothing is counted twice, and a material has no rate point weight of
its own. Nothing is eliminated and the cost is one unknown for each near material face and six for each free solid.
The push $D^T bold(z)$ of the pressures includes the given pressures: the `reference_pressure` of air ends, surface
tension and jumps.

*A material face.* For a face $k$ with ends $a$ and $b$, the blocked area $A_k$ and the `face_mass` $m_k$, the
equation of the face is $m_k w_k = m_k w_(k,"before") + Delta t thin A_k (p_a - p_b)$ plus the viscous terms of the
rate points that read it. A near material face that a rate point misses takes the stick of the missing-face rule (m2)
of @sec-viscosity-solids at $d = h \/ 2$, with $minus.plus 1 \/ h$ on the point and $plus.minus 1 \/ h$ on $w_k$. The
stretch points of the two cells read the blocked part of the face on $w_k$, with $plus.minus A_k \/ V_"open"$, and keep
in $bold(g)$ only the rest of the piece's `solid_volume_rate`, less the material's `coverage_volume_rate`, so the
viscous normal stress of the material's change of velocity in the step is given to the liquid and to the material. A
piece that two blocking sets hold has a near face for each, and the stretch points read every one of them on its own
$w_k$ with its own $A_k$ and coverage, as pressure replaces the coverage of every set.

*Sticking to a free solid or a material.* A free solid and a blocking material always stick, with the surface on the
face plane at $d = h \/ 2$ (a slip length of 0 in the sense of Navier [45]). A missing face of kind (m3) takes
rule (a) at the free solid: the point has the coefficient $minus.plus 1 \/ h$ on its read face and $plus.minus 1 \/ h$
on the six numbers of the solid through $R$ at $Q$. A fitted shear point takes, for a material, the nearest near face
of its axis (first order), and for a free solid the velocity $R bold(xi)$ at its solid point. A driven or fixed solid
stays in `rate_from_solids`; its six coefficients $R$ are also stored beside the rate point, with the index of the
solid, and read only for the force below. A rate point stores the lowest-index solid that has a coefficient other
than 0, since a solid at slip length $+infinity$ is read by no rate point.

*The force on every solid.* After the solve, the momentum that the viscous drag gives solid $s$ in the step is
$ "viscous_push"_s = - Delta t thin R^T E_s^T W (E bold(x) + bold(g)), $
summed over the rate points whose stored solid index is $s$, at the accepted $bold(x)$: six numbers about the origin of
the solid at the start. It is the exchange of momentum across the surface that Uhlmann [44] uses to find the force of a
fluid on a particle, found here from the terms of the solve itself, so no stress is integrated over the surface. Each
sum is one partial for each cell block and then `math::TreeSum` over the blocks in block order. For a free solid
$"pressure_push" + "viscous_push" = M_"solid" (bold(xi)_"after" - bold(xi)_"before_pressure")$ holds up to the tolerance
of the inner loop. The pressure part is the business of the solids module.

*A sealed gas blob.* The pressure $q_j$ of blob $j$ is one more unknown of the outer loop. It is kept, not eliminated:
a connection's velocity answers its end pressures through the viscous velocity solve, so there is no two-point weight
$g_c$ to eliminate it with. The blob is carried like a cell whose faces are its connections. Its equation is
$ E_j = "inflow"_j (bold(u)) + "heat_volume_rate" + \
  "boundary_volume_rate" - S_j (q_j - q_(j,"carried")), $
with $S_j = V_j \/ (gamma p_"atmosphere" Delta t)$ the `gas_squeeze_allowance` of @eq:sealed-gas-row. The far-end
pressure of a connection in every push is $q_j$ plus its `reference_pressure`. The diagonal of the blob is $S_j +
sum_c g_c "connection_scale"_c$, its start is $q_(j,"carried")$, and its sums follow the rule for groups.

*Solvable.* The operator on $(bold(p), bold(q))$ is $Delta t thin D K^(-1) D^T + C$ with $K = M + Delta t thin E^T W
E$ over all unknowns, symmetric and positive definite on the solved ones, and $C = op("diag")("squeeze_allowance",
S_j)$ with $S_j > 0$. It is symmetric and positive semidefinite, and its null space is the constants of the sealed
liquid blobs, which `pressure::ApplyZeroMeanToSealedBlobs` handles as before. The outer loop needs only a response
that is linear in the direction, and the inner loop is not changed.

*Where the terms come from.* Start from the continuous step. In the liquid, backward Euler gives
$rho (bold(v) - bold(v)_"before") \/ Delta t = -nabla p + nabla dot (2 mu thin bold(epsilon)(bold(v)))$ with $nabla dot
bold(v) = 0$ (or the squeezed form of @sec-pressure-law), where $bold(epsilon)(bold(v))$ is the deformation rate of
@eq:deformation-rate (its entries are $D_(a b)$ there; here $D$ without an argument is the flow imbalance operator). Its
weak form is the condition that the new velocity makes stationary
$ F(bold(v)) = 1 / 2 integral rho |bold(v) - bold(v)_"before"|^2 dif V + \
  (Delta t) / 2 integral 2 mu thin bold(epsilon)(bold(v)) : bold(epsilon)(bold(v)) dif V - \
  Delta t integral p thin nabla dot bold(v) dif V $
over the velocities that the liquid, the material and the solids allow. The sum over the rate points is the middle
integral: $integral 2 mu bold(epsilon) : bold(epsilon) dif V = sum_s W_s r_s^2$ (a shear counts twice in the tensor,
hence $4 mu V$). The unknown velocities enter only through the face velocities of the liquid, the velocity of the
material where the liquid touches it, and the motion of a solid where the liquid touches it. Setting the derivative of
$F$ with respect to each unknown to 0 gives the first equation of @eq:viscosity-coupled once for each kind of unknown.
This is why all three have a viscous term, and why that term is $Delta t thin E^T W (E bold(x) + bold(g))$ in each: it
is the derivative of the same sum. The pressure is the multiplier of the volume balance, and its sign gives the push
$-Delta t thin D^T bold(z)$.

*The sign of $D$.* $D$ is the `flow_imbalance` operator of @sec-pressure: inflow minus outflow, so a face from the low
cell to the high cell has $-A$ in the equation of the low cell and $+A$ in that of the high cell. The force of the
pressures on that face is $A (p_"low" - p_"high")$, which is $-(D^T bold(z))_f$, and the volume balance of a cell is
$D bold(x) + b = C (bold(z) - bold(z)_"carried")$: with $C = "squeeze_allowance"$ above 0, a net inflow raises the
pressure. Written with the divergence (outflow minus inflow) as $D$, the signs of both places turn: $+ Delta t thin D^T
bold(z)$ in the first equation and $D bold(x) + C (bold(z) - bold(z)_"carried") = b$ in the second. The two forms are
the same equations; this paper keeps the first, as the code does. With either sign the operator on the pressures is
$Delta t thin D K^(-1) D^T + C$, symmetric and positive.

*A near material face.* The material face $k$ has the velocity $w_k$ along its axis. Two things act on it. The
pressures of its two ends push it with $Delta t thin A_k (p_a - p_b)$, since a pressure $p$ on the blocked area $A_k$ is
the force $A_k p$ (the term of @eq:material-face before the elimination). The liquid beside it drags it: where the
liquid touches the material, the tangential velocity of the two is equal (the stick of a viscous liquid on a solid), so
the point of the liquid at the distance $d$ from the surface with the velocity $u_P$ sees the rate $(u_P - w_k) \/ d$
across it. A rate point at an edge is half the sum of two derivatives, so it gets $plus.minus 1 \/ (2 d)$ on $u_P$ and
$minus.plus 1 \/ (2 d)$ on $w_k$. The surface is taken on the face plane between the read face and the near face,
$d = h \/ 2$, so the coefficients are $plus.minus 1 \/ h$ (@sec-viscosity-solids). The force of the liquid on the
material is the derivative of $1 / 2 Delta t thin W r^2$ with respect to $w_k$, which is $Delta t thin W c thin r$ with
$c = -1 \/ h$: the momentum equation of the face gets its viscous term from the rate point that reads it. For a point
that stands for the liquid volume $V = A d$ between $P$ and the surface, the force is the stress $mu (u_P - w_k) \/ d$
times the area $A$, since $W c^2 = 4 mu A d dot 1 \/ (4 d^2) = mu A \/ d$. Had the point been written with the face
one whole width away and the coefficient $0.5 \/ h$, the force would be four times smaller for the same weight. The
stretch points read $w_k$ as an unknown too: the stretch points of the two cells put $plus.minus A_k \/ V$ on $w_k$,
which adds $Delta t thin W c^2$ to the entry of $w_k$ with itself and couples $w_k$ to the other faces of those cells.
Pressure holds the flow of the piece at $w_k$ (it replaces the material's `coverage_volume_rate` in `solid_volume_rate`
with $A_k w_k$), so the stretch rates of a cell still add up to minus its flow imbalance over its open volume. Read
at $w_(k,"before")$ through `solid_volume_rate` instead, the blocked part would pin the liquid beside the material to
its velocity before pressure with a weight that grows with $mu$: the top faces of a layer that sink into a closed box
of liquid with no gravity keep 24.8 % of their velocity after a step at $mu = 10^3$ Pa s and 27.3 % at $10^6$ Pa s,
and 1.2 % and 0.0016 % read on $w_k$. The operator is symmetric and positive with either $E$, whatever the rate
points read (see why the dense reference is symmetric and positive, below). The slide of the earlier text, a missing
face replaced by the rule of the free surface, does not survive: the material sticks.

*A free solid.* The solid has the mass $m$, the inertia tensor $I_"start"$ about its origin, which is its centre of
mass, and the motion $bold(xi) = (V, Omega)$. Its momentum changes by the impulse of the pressures and of the viscous
stress. A cell whose closed face piece of area $A$ lies on the solid, with the normal $n$ out of the liquid, pushes it
with the force $A thin n thin p$ at the point $y$ of the piece and the torque $(y - "origin") times A thin n thin p$,
so the push per unit of pressure is $(A thin n, A thin (y - "origin") times n)$, the `FreeSolidPush`. The liquid at
the piece moves with the solid, with the normal velocity $n dot (V + Omega times (y - "origin")) = n dot V + ((y -
"origin") times n) dot Omega$, so the `solid_volume_rate` of the piece is $A$ times that: the same six numbers as the
push. $D_xi$ is minus the push, the sign of a solid that moves out along the normal and draws the liquid after it. The
viscous part is the same derivative as for the material. A rate point that reads the solid at $Q$ reads the velocity
$e_a dot V + ((Q - "origin") times e_a) dot Omega$ along axis $a$, which is $R bold(xi)$, so its entries on the six
numbers are $c thin R$, and the block of the solid is $M_"solid" + Delta t thin R^T E_s^T W E_s R$ with $M_"solid" =
op("diag")(m I_3, I_"start")$. (The block is block diagonal, with the mass and the tensor as its two blocks, only when
the origin is the centre of mass; otherwise it holds the coupling $m [r]_times$ between the two parts. The builders
require it: `origin_at_start` is the centre of mass, $I_"start"$ is in world axes about it, and the motion given to
the contact code, the velocity of the centre of the solid's pose, is $V + Omega times ("centre" - "origin")$.) The
push of the pressures $-Delta t thin D_xi^T bold(z)$ plus the viscous push $-Delta t thin R^T E_s^T W (E bold(x) +
bold(g))$ is $M_"solid" (bold(xi) - bold(xi)_"before")$: the identity of the paragraph on the force on every solid.
As a material is, the solid is read at its unknown motion in the stretch points too. A stretch point of a cell whose
face piece of area $A$ the solid closes puts $plus.minus A \/ V_"open"$ times $R(y) bold(xi)$ into its rate, with $y$
the centre of the piece, and nothing of that piece into $bold(g)$, so $E = [E_u thin E_w thin E_s R]$. Pressure holds
the flow of the piece at $bold(xi)$ as well (the `solid_volume_rate` at $bold(xi)_"before"$ plus the push times the
change), so the stretch rates of a cell still add up to minus its flow imbalance over its open volume. Read at
$bold(xi)_"before"$ instead, through `solid_volume_rate`, the stretch point would pin the liquid beside the solid to
the motion before pressure with a weight $2 mu V_"cell"$ that grows with the viscosity: the drag on the solid would
then stop growing with $mu$. A cube that sinks in a closed box of syrup, read that way, keeps 10.7 % of its speed
after a step at $mu = 10^3$ Pa s and still 6.5 % at $10^6$ Pa s, where the share should fall as $1 \/ mu$; read at
$bold(xi)$, it keeps 4.2 % and 0.0045 %. Both forms give a symmetric and positive $M + Delta t thin E^T W E$. A
piece that the solid blocks only in part, its nearest solid within 1.5 cell widths, is read the same way: its blocked
area $A_b$ puts $plus.minus A_b \/ V_"open"$ times $R(y) bold(xi)$ into the rate and nothing into $bold(g)$. Kept in
$bold(g)$ at $bold(xi)_"before"$, the blocked parts of a sphere settling in syrup, whose motion before pressure holds a
step of gravity, move faster than the sphere, and the sphere falls 3.6 times too fast.

*A sealed gas blob.* Gas with $p V^gamma$ constant obeys $Delta q = -gamma p_0 Delta V \/ V$ for a small change about
the background pressure $p_0$ of the blob (its absolute pressure, `background_pressure`, not the atmosphere's). Liquid
that flows in squeezes the gas, and heat at a fixed volume raises the pressure in the same way as an inflow of the
same volume rate would, so in one step $Delta q = gamma p_0 ("inflow" + "heat_volume_rate" + "boundary_volume_rate")
Delta t \/ V$. That is $S_j (q_j - q_(j,"carried")) = "inflow" + "heat_volume_rate" + "boundary_volume_rate"$ with
$S_j = V \/ (gamma p_0 Delta t)$: the equation of a cell, with $S_j$ for its squeeze allowance. The inflow is the open
area times the velocity of the connection faces, the same $D bold(u)$ as for a cell. When the blob is the low end of a
connection face, its push on the face is $A (q_j + o - p)$, with the offset $o$ of the connection (the
`reference_pressure` less $q_j$) in the given push. The column of $q_j$ in the push is therefore the matrix row of $D$
of the blob, with the sign of @eq:viscosity-coupled.

*Why the dense reference is symmetric and positive.* $K = M + Delta t thin E^T W E$ is a Gram matrix of the rate
points plus a positive diagonal (the masses and the inertia tensor), so it is symmetric and positive definite on all
of $bold(x)$, for any set of rate points. The operator on the pressures is $Delta t thin D K^(-1) D^T + C$. Its first
part is symmetric and positive semidefinite, and $C$ is positive on the blobs and on the cells that can be squeezed.
Its null space is the constants of a sealed liquid blob that no solid or material pushes. The reference builds the
push from the forces and $D$ from the flow of volume, separately, and its test shows that they are minus each other
entry by entry. Giving the near face's flow the wrong sign makes the operator of the pressures asymmetric, and the wrong
sign of the angular part of $R$ turns the entry of a liquid face with the angular velocity from $-0.003$ to $+0.003$.
The sparse code stores each coefficient
scaled by $hat(c) = sqrt(Delta t W) c$. Then $Delta t thin E^T W E = hat(E)^T hat(E)$ and the stored rate is
$sqrt(Delta t W)$ times the plain rate, so a sparse result maps onto the plain form by dividing each stored
coefficient by $sqrt(Delta t W)$ of its point.

*What the steps do with these terms.* Step 6 adds each material face's `face_mass` and the sum of its squared
coefficients, and the six-by-six block of each solid, which is factored once; the pressure diagonal scales a material
face by $"face_mass" \/ "velocity_diagonal"$ and leaves the solids out. Step 7 takes the base momentum with the blob
form of the push at $p = 0$, $q = 0$. Step 8 starts $q$ at its carried value. Step 9 adds the push of the pressures on
the materials and solids. Steps 10 and 11 take the volume errors and responses of cells and blobs, and every dot
product adds the cell part and the blob part, each by `math::TreeSum`, in that order; the part of the solids belongs to
the dot products of the inner loop. Step 12
writes the velocity of each material face after the solve, the motion of each free solid, the push of the drag on every
solid and $q$ as the `sealed_gas_pressure`. The velocity of a blocking material's face is the solved $w$ of the near
face that points at it, and the elimination of @sec-coupled-solve is not called. Nothing here reads sealed gas one step
late.

*Compared with pressure's solve.* @sec-coupled-solve eliminates each blob: $q_j$ is recovered from the pressures of its
cells by a closed form, and the blob enters the operator of the cells as a rank-one term. This solve cannot do that,
because the velocity of a connection answers its end pressures through the inner loop, so $q_j$ stays an unknown of the
outer loop, standing where the pressure of a cell stands. The pieces that the outer loop calls for the cells are called
in their form with a buffer of blob values: the own weight, which gives the blob the diagonal $S_j + sum_c g_c
"connection_scale"_c$, the start pressure, the push, the volume error and the check. A blob therefore has the equation
and the limit that it has in pressure, and its direction is its volume error over its diagonal. The blob entries are
kept with the cell entries in every pair of direction and response, and in every dot product. A test solves the open
twin of the reference scene (the blob, the face between cells 1 and 3 open, the plate driven) with the joint solve and
with the dense reference, and the velocities, the cell pressures and $q_j$ agree to $10^(-8)$ of the largest of each.
Open gas, slivers, held blobs and cells that touch gas still reach the liquid through the pressure of gas at an air
end, as in @sec-coupled-solve.

== What viscosity does not do yet <sec-viscosity-exclusions>

Four geometric cases were rejected before the solve starts, each with its own error, so that a scene never gets an
answer the method cannot give; the inclined solid is now lifted, and three remain. The step makes one flag for each
from the scene, and the check `CheckViscosityCanRun` returns the error of the first flag that is set, in the order
below. The rate points for all four cases are built by the rules above; only the check keeps them out of a run.

*A solid through cells.* `kSolidThroughCellsNotSupported`, flag `has_solid_through_cells`: a fixed or driven solid
whose own axes are the world axes up to quarter turns (a box, a flat solid, a plate or a closed side of the domain
box) has a plane that is off the face planes of a cell of viscous liquid that it touches at the start of the step. The
face planes of cells of width $w$ lie at $o + k w$, with $o$ the origin of the grid on that axis and $k$ a whole number;
a plane at the coordinate $p$ is off them when $t = (p - o) \/ w$ has $|t - "round"(t)|$ above `kSolidPlaneTolerance`.
A driven solid that moves along the normal of such a plane, or turns, also sets the flag, since it leaves the planes
within the step, and a round driven solid always does.
The error is lifted when a shear channel of 32 cells across, with a driven plate at the height $z_w$ = 0.53, 0.51 and
0.515625 m (0.96, 0.32 and 0.5 of a cell into a cell), moving at $U = 1$ m/s in a liquid of viscosity $mu = 1$ Pa s,
gives through fitted points the force per area $mu U \/ z_w$ of the straight profile within 5 % in each of the three
runs.

*An inclined solid, lifted.* `kInclinedSolidNotSupported`, flag `has_inclined_solid`: a solid that touches viscous
liquid and whose surface is not aligned with the world axes. That is a box or a plane whose axes are not the world axes,
every round solid (a sphere or a cylinder is inclined almost everywhere on its surface), and every free solid, because
it may turn. The error is lifted, so the check no longer returns it: a scene with a free solid or a fixed round solid in
viscous liquid runs, and a driven round solid is still a solid through cells. Linear shear between two plates 0.25 m
apart, tilted 30 degrees about the Y axis, with the upper plate moving at 0.5 m/s along its plane, gives the force per
area $mu U \/ "spacing" = 2$ Pa on the middle third of the plate within 10 % after 10 steps (2.156 Pa). The force on a
tilted plate needs the stretch points as well as the shear points: a stretch point whose face piece a fixed or driven
solid blocks reads that solid's flow, and stores its coefficients for the force on it. The steps start at the straight
profile, which is not the steady state of the discrete scheme at 30 degrees, so the force still grows over the steps:
1.94, 2.156 and 2.253 Pa after 5, 10 and 20 steps, the last outside 10 %.

*A size change.* `kSizeChangeNotSupported`, flag `has_size_change_at_surface_solid_or_viscosity_change`: a change of
cell size that the liquid surface, a solid or a change of cell viscosity touches. Bulk viscous liquid across a size
change, away from all three, is allowed. The error is lifted when linear shear across a size change with the viscosity
changing by the ratios 1, 10 and 1000 gives the force $2 \/ (1 + 1 \/ "ratio")$, and planar extension with cells twice
as wide past the change gives a force per area that is continuous across it, each within 10 %.

*A thin solid.* `kThinSolidNotSupported`, flag `has_thin_solid_in_viscous_liquid`: a plate, or a box, thinner than a
cell of viscous liquid that it touches along one of its own axes, with cells of viscous liquid on both its sides along
that axis, whether it is fixed, driven or free. On the cell planes such a solid splits the edges beside it, and off
them a rate point would read a shear across it. This error is not lifted in this module.

The first three errors are lifted one at a time, and each only when its test meets its target (the inclined solid
first); a test that misses leaves
the error in place and is recorded as open, with its measured numbers, and the work goes on. An error that stays means
that the solid is built and tested but closed to scenes. One more error is not geometric: `kSolveInBatchesNotSupported`,
returned by `BuildViscosityBuffers` for `max_loaded_blocks` above 0, stays until the batched solve is built (end of
@sec-viscosity-solve). Snow is not excluded: it has no viscosity, its response comes through the internal force, and a
bed of snow under syrup is an ordinary scene.

== When viscosity is not visible <sec-viscosity-advice>

The advice of the planner compares the viscosity of a liquid with the smoothing that the transfer between particles
and grid already applies. The smoothing figure `nu_num = (1 - alpha) h^2 / (4 dt)` is this project's derivation from the
filter analysis of Hammerquist and Nairn (2017), not a published value. The analysis itself is in Hammerquist and
Nairn [46]; the step from the filter to the figure is made here, and it rests on the assumptions given below.

*From the filter to a diffusion.* A quadratic B-spline weight has the Fourier transform $op("sinc")^3$, with
$op("sinc") (x) = sin(pi x) \/ (pi x)$ and $x$ the wavenumber in cycles per cell. One round trip, the grid to the
particles and back, applies the weight twice and filters a mode by $op("sinc")^6 (x)$. For a mode of angular
wavenumber $kappa = 2 pi x \/ h$ and small $kappa h$, $op("sinc") (x)^6 approx 1 - (pi x)^2 = 1 - (kappa h)^2 \/ 4$.
One implicit diffusion step of viscosity $nu$ damps the same mode by the factor $1 \/ (1 + nu kappa^2 Delta t)$, which
is $1 - nu kappa^2 Delta t$ to first order. Setting the two damping terms equal gives $nu_"PIC" = h^2 \/ (4 Delta t)$.
A liquid that keeps the share $alpha$ of its own velocity (`own_motion_kept`) is filtered only on the rest, so the
smoothing is $nu_"num" = (1 - alpha) h^2 \/ (4 Delta t)$, and the ratio of the viscosity $nu$ of the liquid to it is $
r = nu / nu_"num" = (4 N) / (1 - alpha), quad N = (nu Delta t) / h^2, $ with no ratio when $alpha = 1$: a liquid that
keeps all its own motion has no smoothing figure. In 3D the filter is a product of the three axes and its leading term
is the same Laplacian, so $r$ does not depend on the scale of a feature that the grid resolves.

*What it assumes.* Particles of equal mass, uniform within a cell: true for about eight particles of a cell's own
size in each cell (the rest volume of a particle is $(w \/ 2)^3$), so $h$ is the smallest cell width, where the surface
and the smallest features are; and quadratic weights. The largest step gives the smallest $nu_"num"$ of the run, so the
ratio taken at the largest step is an upper bound over the run, since no step of the run gives a larger ratio, so the
ratio test, which advises 0 only when even that ratio is below 0.1, errs on the side of keeping the viscosity.

*The smallest feature, and the Reynolds number.* The second number is the decay of the smallest feature that the grid
keeps faithfully, a sine wave $4$ cells long, which has $kappa = pi \/ (2 h)$, over the duration $T$ of the run. With
$D = nu T \/ h^2$ the change is $1 - exp(-nu kappa^2 T) = -"expm1"(-pi^2 D \/ 4)$. The advice is to set the viscosity to
0 when $r < 0.1$ or when this change is below 0.01, which is $D < 4 ln(1 \/ 0.99) \/ pi^2 = 4.0732477 dot 10^(-3)$.
The Reynolds number $U L \/ nu$, with $nu$ the viscosity over the density, $U = sqrt(2 g L)$ and $L$ the smallest extent
of the domain box, is printed for information. A viscosity of 0 also moves the liquid from the joint solve to
`SolvePressure`, where it slides along solids instead of sticking, and the printed lines say so.

// Every floating figure and procedure is placed before the references start.
#place.flush()

= References

#block[
  #set text(size: 9pt)
  #set par(justify: false, first-line-indent: 0pt, hanging-indent: 1.8em, spacing: 0.75em)
  #include "references.typ"
]
