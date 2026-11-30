// Figure <fig-fixed-order>: the worked example of <eq-two-partials>. Left, one face f reached by the particles of two
// source blocks, each particle numbered in visit order and labelled with its contribution to the momentum. Right, the
// sums: one partial for each source block, added by block index, in the face-owned loop and in a block-owned scheme
// alike (the same values), against one running sum over the whole visit, which gives another value and is not used.

#import "../figure_style.typ": *

// Draws one source block named `name` with its two cells, from `low-x` to `low-x + 1.9`: each cell holds a particle,
// its place in the visit and its contribution. `contributions` and `visit-numbers` run from the lower cell up.
#let draw-source-block(name, low-x, title, visit-numbers, contributions) = {
  import cetz.draw: *
  let label = text.with(size: inset-label-size)
  rect(
    (low-x, 0),
    (low-x + 1.9, 2.7),
    radius: 0.12,
    stroke: (paint: black, thickness: guide-stroke, dash: "dashed"),
  )
  content((low-x + 0.95, 2.7), anchor: "south", padding: 0.06, label(title))
  for (index, contribution) in contributions.enumerate() {
    let cell-low = 0.15 + index * 1.2
    rect((low-x + 0.15, cell-low), (low-x + 1.75, cell-low + 1.2), fill: white, stroke: guide-stroke + black)
    let particle-point = (low-x + 0.55, cell-low + 0.6)
    particle-dot(particle-point)
    circle((low-x + 0.35, cell-low + 1.0), radius: 0.15, fill: white, stroke: guide-stroke + black)
    content((low-x + 0.35, cell-low + 1.0), padding: 0.0, text(size: 5.5pt, str(visit-numbers.at(index))))
    content((low-x + 0.8, cell-low + 0.6), anchor: "west", padding: 0.06, label(contribution))
  }
}

// Draws a result line at height `height`: the two partials, their sum, and a title above.
#let draw-partials-line(name, height, title, first-partial, second-partial, total) = {
  import cetz.draw: *
  let label = text.with(size: inset-label-size)
  content((5.4, height + 0.75), anchor: "west", padding: 0.0, label(title))
  labelled-box("first-" + name, (6.25, height), 1.7, 0.9, label(first-partial))
  content((7.4, height), label[+])
  labelled-box("second-" + name, (8.55, height), 1.7, 0.9, label(second-partial))
  coloured-arrow((9.4, height), (9.95, height), small: true)
  labelled-box("total-" + name, (10.8, height), 1.7, 0.9, label(total), box-fill: fill-emphasis)
}

#let fixed-order-figure() = figure-canvas({
  import cetz.draw: *
  let label = text.with(size: inset-label-size)

  // Left: the face and its two source blocks.
  draw-source-block("block-0", 0.0, [block 0], (1, 2), ($10^16$, $1$))
  draw-source-block("block-1", 2.5, [block 1], (3, 4), ($-10^16$, $1$))
  line((2.2, -0.15), (2.2, 2.85), stroke: 2.2 * geometry-stroke + palette.liquid)
  content((2.2, -0.15), anchor: "north", padding: 0.06, label[face _f_])

  // Right: the partials.
  draw-partials-line(
    "loop",
    3.6,
    "face-owned loop (CPU and GPU)",
    [block 0 \ $10^16$],
    [block 1 \ $-10^16$],
    [sum \ $0$],
  )
  draw-partials-line(
    "block",
    1.7,
    "block-owned scheme",
    [block 0 \ $10^16$],
    [block 1 \ $-10^16$],
    [sum \ $0$],
  )
  content((5.4, -0.1 + 0.75), anchor: "west", padding: 0.0, label[one running sum (not used)])
  labelled-box("running", (10.8, -0.1), 1.7, 0.9, label[sum \ $1$], box-fill: white)
})
