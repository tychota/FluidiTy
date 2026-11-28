// Figure <fig-grouping>: six particles before and after GroupParticlesByBlock. The strip at the top is a slice of the
// grid, y from 0 to 1 and z from 0 to 1, with x running right from 0 to 8: three cell blocks, the third of smaller
// cells. Under it, the particle arrays before the grouping (the order in which the particles were added) and after
// it (the order of block, then cell place, then id). The indexes change; the ids do not.

#import "../figure_style.typ": *

#let particle-grouping-figure() = figure-canvas({
  import cetz.draw: *

  let scale = 1.25
  let origin-x = 1.0
  let strip-y = 6.1
  let sx(x) = origin-x + scale * x
  let sy(y) = strip-y + scale * y

  // Colour of each cell block: block 0 holds x 0 to 4, block 1 holds the size level 0 cells of x 4 to 8 except the
  // cell at x 4 to 5, and block 2 holds that cell's eight children, of size level 1.
  let block-fill = (
    palette.liquid.lighten(70%),
    palette.muted.lighten(30%),
    palette.particle.lighten(60%),
  )
  // The six particles, in the order they were added: (id, x, y, block). Their z is 0.5 or 0.25 and is not drawn.
  let particles = (
    (1, 5.5, 0.5, 1),
    (2, 0.5, 0.5, 0),
    (3, 4.25, 0.25, 2),
    (4, 0.6, 0.4, 0),
    (5, 4.75, 0.25, 2),
    (6, 1.5, 0.5, 0),
  )

  // The cells: background of each block, then the cell lines.
  rect((sx(0), sy(0)), (sx(4), sy(1)), fill: block-fill.at(0), stroke: none)
  rect((sx(4), sy(0)), (sx(8), sy(1)), fill: block-fill.at(1), stroke: none)
  rect((sx(4), sy(0)), (sx(5), sy(1)), fill: block-fill.at(2), stroke: none)
  for column in range(9) {
    line((sx(column), sy(0)), (sx(column), sy(1)), stroke: guide-stroke + black)
  }
  line((sx(0), sy(0)), (sx(8), sy(0)), stroke: guide-stroke + black)
  line((sx(0), sy(1)), (sx(8), sy(1)), stroke: guide-stroke + black)
  line((sx(4.5), sy(0)), (sx(4.5), sy(1)), stroke: guide-stroke + black)
  line((sx(4), sy(0.5)), (sx(5), sy(0.5)), stroke: guide-stroke + black)
  // The blocks' outlines.
  rect((sx(0), sy(0)), (sx(4), sy(1)), stroke: geometry-stroke + black)
  rect((sx(4), sy(0)), (sx(8), sy(1)), stroke: geometry-stroke + black)
  rect((sx(4), sy(0)), (sx(5), sy(1)), stroke: 1.6 * geometry-stroke + black)
  content((sx(2), sy(1) + 0.45), [block 0])
  content((sx(6.5), sy(1) + 0.45), [block 1])
  content((sx(4.5), sy(1) + 0.45), [block 2])
  content((0, sy(0.5)), anchor: "west", [grid])

  // The particles with their ids: above the dot, except id 4, whose dot lies just below id 2's, and ids 3
  // and 5, whose small cells are too narrow for a label: theirs stand below the strip, under the dot, clear of
  // every line.
  for (id, x, y, block) in particles {
    particle-dot((sx(x), sy(y)), colour: block-fill.at(block).darken(30%))
    let below-strip = id == 3 or id == 5
    let label-x = sx(x)
    let label-y = if below-strip { sy(0) - 0.3 } else if id == 4 { sy(y) - 0.28 } else { sy(y) + 0.28 }
    content((label-x, label-y), text(weight: "bold")[#id])
  }

  // The arrays before and after the grouping.
  let before-y = 3.7
  let after-y = 1.7
  let box-width = 0.9
  let box-height = 0.5
  let place-x(index) = 2.6 + 1.5 * index
  content((0, before-y), anchor: "west", [before])
  content((0, after-y), anchor: "west", [after])
  content((0, before-y - 0.55), anchor: "west", text(size: inset-label-size)[place added])
  content((0, after-y - 0.55), anchor: "west", text(size: inset-label-size)[index])
  let after-ids = (2, 4, 6, 1, 3, 5)
  let before-ids = particles.map(particle => particle.at(0))
  let block-of(id) = particles.find(particle => particle.at(0) == id).at(3)
  for (index, id) in before-ids.enumerate() {
    labelled-box(
      "before-" + str(index),
      (place-x(index), before-y),
      box-width,
      box-height,
      box-fill: block-fill.at(block-of(id)),
    )[id #id]
    content((place-x(index), before-y - 0.55), text(size: inset-label-size)[#index])
  }
  for (index, id) in after-ids.enumerate() {
    labelled-box(
      "after-" + str(index),
      (place-x(index), after-y),
      box-width,
      box-height,
      box-fill: block-fill.at(block-of(id)),
    )[id #id]
    content((place-x(index), after-y - 0.55), text(size: inset-label-size)[#index])
    let before-index = before-ids.position(candidate => candidate == id)
    coloured-arrow(
      "before-" + str(before-index) + ".south",
      "after-" + str(index) + ".north",
      colour: black,
      stroke-width: guide-stroke,
      small: true,
    )
  }

  // group_begin under the grouped arrays: the first index of each block's group, and the end.
  let begin-y = after-y - 1.25
  content((0, begin-y), anchor: "west", code-label("group_begin"))
  let begins = (0, 3, 4, 6)
  let bracket-y = after-y - 0.95
  for (block, (first, last)) in ((0, 2), (3, 3), (4, 5)).enumerate() {
    let left-x = place-x(first) - box-width / 2
    let right-x = place-x(last) + box-width / 2
    line(
      (left-x, bracket-y + 0.08),
      (left-x, bracket-y),
      (right-x, bracket-y),
      (right-x, bracket-y + 0.08),
      stroke: guide-stroke + black,
    )
  }
  for (entry, begin) in begins.enumerate() {
    // Entry k stands on the left edge of block k's group; the last entry on the right edge of the last group.
    let x = if entry < 3 { place-x(begin) - box-width / 2 } else { place-x(5) + box-width / 2 }
    content((x, begin-y), text(weight: "bold")[#begin])
  }
})
