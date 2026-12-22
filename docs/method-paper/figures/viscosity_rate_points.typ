// Figure <fig-viscosity-rate-points>: one cell in the XZ plane (X to the right, Z up) among its eight neighbours of
// the same size. The cell's stretch points sit at its centre and read the two sides of the cell along their axis;
// its four corners carry the edge shear points of this axis pair. The top right corner shows what an edge shear
// point reads (the four faces around the corner, one pair across the edge in each direction) and what it weighs
// (the four liquid quarters that meet there, one from each cell). The cell's own quarters at the other three corners
// are tinted lightly. The Y stretch point lies behind the X and Z ones and is not drawn.

#import "../figure_style.typ": *

#let viscosity-rate-points-figure() = figure-canvas({
  import cetz.draw: *

  let label = text.with(size: inset-label-size)
  let cell-width = 2.4
  let half = cell-width / 2
  let quarter-fill = palette.liquid.lighten(75%)
  let weighed-fill = palette.liquid.lighten(45%)

  // The nine cells; the middle one is the cell of the figure.
  for column in range(3) {
    for line-index in range(3) {
      let is-middle = column == 1 and line-index == 1
      rect(
        (column * cell-width, line-index * cell-width),
        ((column + 1) * cell-width, (line-index + 1) * cell-width),
        fill: if is-middle { white } else { fill-plain },
        stroke: guide-stroke + black,
      )
    }
  }

  // The cell's own four quarters, the corner square of half the cell width at each corner.
  let low = cell-width
  let high = 2 * cell-width
  for (corner-x, corner-z) in ((low, low), (high, low), (low, high), (high, high)) {
    let direction-x = if corner-x == low { 1 } else { -1 }
    let direction-z = if corner-z == low { 1 } else { -1 }
    rect(
      (corner-x, corner-z),
      (corner-x + direction-x * half, corner-z + direction-z * half),
      fill: quarter-fill,
      stroke: none,
    )
  }

  // The four quarters the top right corner point weighs: one from each of the four cells around it.
  rect(
    (high - half, high - half),
    (high + half, high + half),
    fill: weighed-fill,
    stroke: guide-stroke + palette.liquid,
  )
  line((high, high - half), (high, high + half), stroke: guide-stroke + palette.liquid)
  line((high - half, high), (high + half, high), stroke: guide-stroke + palette.liquid)
  rect((low, low), (high, high), fill: none, stroke: geometry-stroke + black)

  // The face velocities: an arrow along +axis at the middle of each face. The first four are the sides of the
  // middle cell; the last two are the further faces the top right corner reads.
  let face-arrow(centre-x, centre-z, is-along-x) = {
    let arrow-half = 0.38
    let (start, tip) = if is-along-x {
      ((centre-x - arrow-half, centre-z), (centre-x + arrow-half, centre-z))
    } else {
      ((centre-x, centre-z - arrow-half), (centre-x, centre-z + arrow-half))
    }
    coloured-arrow(start, tip, colour: palette.liquid.darken(25%), stroke-width: 1.4 * geometry-stroke, small: true)
  }
  let middle = 1.5 * cell-width
  for (centre-x, centre-z, is-along-x) in (
    (low, middle, true),
    (high, middle, true),
    (middle, low, false),
    (middle, high, false),
    (high, high + half, true),
    (high + half, high, false),
  ) {
    face-arrow(centre-x, centre-z, is-along-x)
  }

  // The stretch points: lines from the centre to the two sides along each axis, and the centre dot.
  for (side-x, side-z) in ((low, middle), (high, middle), (middle, low), (middle, high)) {
    line((middle, middle), (side-x, side-z), stroke: (paint: palette.solid, thickness: guide-stroke, dash: "dashed"))
  }
  for (side-x, side-z) in ((low, middle), (middle, low)) {
    face-arrow(side-x, side-z, side-z == middle)
  }
  circle((middle, middle), radius: 0.11, fill: palette.solid, stroke: none)

  // What the top right corner point reads: dotted lines to its four faces, from the corner.
  for (face-x, face-z) in ((high, middle), (high, high + half), (middle, high), (high + half, high)) {
    line(
      (high, high),
      (face-x, face-z),
      stroke: (paint: palette.highlight, thickness: 1.4 * guide-stroke, dash: "dotted"),
    )
  }

  // The four edge shear points of the cell, one at each corner.
  for (corner-x, corner-z) in ((low, low), (high, low), (low, high), (high, high)) {
    rect(
      (corner-x - 0.1, corner-z - 0.1),
      (corner-x + 0.1, corner-z + 0.1),
      fill: palette.highlight,
      stroke: 0.5 * geometry-stroke + white,
    )
  }

  // The width of a cell.
  dimension-line((low, -0.3), (high, -0.3))
  content((middle, -0.3), anchor: "north", padding: 0.08, label[$h$])

  // The legend.
  let legend-x = 8.0
  let legend-text(point, body) = content(
    point,
    anchor: "west",
    padding: 0.0,
    box(width: 3.3cm, {
      set par(justify: false)
      align(left, label(body))
    }),
  )
  circle((legend-x, 6.6), radius: 0.11, fill: palette.solid, stroke: none)
  legend-text((legend-x + 0.4, 6.6), [stretch point: at the centre, reads the two sides along its axis])
  rect(
    (legend-x - 0.1, 5.3 - 0.1),
    (legend-x + 0.1, 5.3 + 0.1),
    fill: palette.highlight,
    stroke: 0.5 * geometry-stroke + white,
  )
  legend-text((legend-x + 0.4, 5.3), [edge shear point: at a corner])
  line(
    (legend-x - 0.25, 4.2),
    (legend-x + 0.25, 4.2),
    stroke: (paint: palette.highlight, thickness: 1.4 * guide-stroke, dash: "dotted"),
  )
  legend-text((legend-x + 0.4, 4.2), [the four faces the corner reads])
  face-arrow(legend-x, 3.2, true)
  legend-text((legend-x + 0.4, 3.2), [face velocity])
  rect(
    (legend-x - 0.2, 2.2 - 0.2),
    (legend-x + 0.2, 2.2 + 0.2),
    fill: weighed-fill,
    stroke: guide-stroke + palette.liquid,
  )
  legend-text((legend-x + 0.4, 2.2), [the four liquid quarters it weighs])
  rect((legend-x - 0.2, 1.1 - 0.2), (legend-x + 0.2, 1.1 + 0.2), fill: quarter-fill, stroke: none)
  legend-text((legend-x + 0.4, 1.1), [a liquid quarter of the cell])

  // Axes.
  coloured-arrow((legend-x - 0.2, -0.2), (legend-x + 0.9, -0.2), small: false)
  coloured-arrow((legend-x - 0.2, -0.2), (legend-x - 0.2, 0.9), small: false)
  content((legend-x + 1.1, -0.2), anchor: "west", padding: 0.04, text(weight: "bold")[X])
  content((legend-x - 0.2, 1.1), anchor: "south", padding: 0.04, text(weight: "bold")[Z])
})
