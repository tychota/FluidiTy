// Figure <fig-partly-filled-cell>: a cell that a slanted solid and the liquid plane cross, and the six tetrahedra that
// carry its volume. Left: the cell in the paper's oblique projection, the solid under a slanted top, the liquid plane
// across it, the diagonal from corner 0 to corner 7 that all six tetrahedra share, and the +X face piece cut into two
// triangles along its own diagonal. Right: the six tetrahedra, each with its corner numbers; the first shows its
// clipped piece, the cut of the liquid plane through it.

#import "../figure_style.typ": *

#let partly-filled-cell-figure() = figure-canvas({
  import cetz.draw: *

  let label = text.with(size: inset-label-size)
  let corner-number-label(number) = text(size: inset-label-size, weight: "bold", str(number))

  // Corner `number` of a cube of edge `edge` as a 3D point: bit 0 is the x side, bit 1 the y side, bit 2 the z side.
  let corner-point(number, edge) = (
    calc.rem(number, 2) * edge,
    calc.rem(calc.quo(number, 2), 2) * edge,
    calc.quo(number, 4) * edge,
  )
  let cube-edges = ((0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7))
  let hidden-edges = ((0, 2), (2, 3), (2, 6))

  // Left: the cell. Heights are fractions of the edge.
  let edge = 2.8
  let at(x, y, z) = project((x * edge, y * edge, z * edge))
  let liquid-plane-height = 0.62
  let solid-height-low = 0.12
  let solid-height-high = 0.4

  // The solid: its right side, slanted top and front, in this order so nearer faces cover farther ones.
  line(at(1, 0, 0), at(1, 1, 0), at(1, 1, solid-height-high), at(1, 0, solid-height-high), close: true,
    fill: fill-solid, stroke: guide-stroke + palette.solid)
  line(at(0, 0, solid-height-low), at(1, 0, solid-height-high), at(1, 1, solid-height-high),
    at(0, 1, solid-height-low), close: true, fill: palette.solid.lighten(60%), stroke: guide-stroke + palette.solid)
  line(at(0, 0, 0), at(1, 0, 0), at(1, 0, solid-height-high), at(0, 0, solid-height-low), close: true, fill: fill-solid,
    stroke: guide-stroke + palette.solid)
  line(at(0, 0, solid-height-low), at(1, 0, solid-height-high), stroke: surface-stroke)

  // The cube.
  for (low, high) in cube-edges {
    let is-hidden = (low, high) in hidden-edges
    let dashed-stroke = (paint: black, thickness: guide-stroke, dash: "dashed")
    let stroke = if is-hidden { dashed-stroke } else { geometry-stroke + black }
    line(project(corner-point(low, edge)), project(corner-point(high, edge)), stroke: stroke)
  }

  // The liquid plane, drawn across the cell.
  line(at(0, 0, liquid-plane-height), at(1, 0, liquid-plane-height), at(1, 1, liquid-plane-height),
    at(0, 1, liquid-plane-height), close: true, fill: palette.liquid.transparentize(70%),
    stroke: geometry-stroke + palette.liquid)

  // The +X face piece, cut along the diagonal from corner 1 to corner 7 into the triangles {1, 3, 7} and {1, 5, 7}.
  line(project(corner-point(1, edge)), project(corner-point(3, edge)), project(corner-point(7, edge)), close: true,
    fill: fill-emphasis.transparentize(30%), stroke: guide-stroke + palette.highlight)
  line(project(corner-point(1, edge)), project(corner-point(7, edge)),
    stroke: 1.6 * geometry-stroke + palette.highlight)

  // The diagonal shared by the six tetrahedra.
  line(project(corner-point(0, edge)), project(corner-point(7, edge)), stroke: (
    paint: palette.highlight,
    thickness: 1.6 * geometry-stroke,
    dash: "dotted",
  ))

  for number in range(8) {
    let (point-x, point-y) = project(corner-point(number, edge))
    let direction = (
      (-1, -1),
      (1, -1),
      (-1, 1),
      (1, 1),
      (-1, -1),
      (1, -1),
      (-1, 1),
      (1, 1),
    ).at(number)
    content((point-x + 0.2 * direction.at(0), point-y + 0.2 * direction.at(1)), corner-number-label(number))
  }
  content(at(0.5, 0, 0.02), anchor: "south", label[solid])
  content(at(1.0, 1.02, liquid-plane-height), anchor: "west", padding: 0.12, text(fill: palette.liquid.darken(25%),
    size: inset-label-size)[liquid plane])
  content((3.7, -0.75), anchor: "north", label[face piece and its diagonal])
  line((3.7, -0.75), at(1, 0.3, 0.3), stroke: guide-stroke, mark: small-arrow-mark)

  // Right: the six tetrahedra, three in each of two lines.
  let tetrahedra = ((0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7), (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7))
  let part-edge = 1.15
  let plane-height-in-part = liquid-plane-height * part-edge
  for (index, corners) in tetrahedra.enumerate() {
    let origin-x = 6.0 + calc.rem(index, 3) * 2.15
    let origin-y = 2.9 - calc.quo(index, 3) * 2.6
    let place(number) = {
      let (x, y, z) = corner-point(number, part-edge)
      let (point-x, point-y) = project((x, y, z))
      (origin-x + point-x, origin-y + point-y)
    }
    for first in range(4) {
      for second in range(first + 1, 4) {
        let is-diagonal = corners.at(first) == 0 and corners.at(second) == 7
        let stroke = if is-diagonal {
          1.4 * geometry-stroke + palette.highlight
        } else {
          geometry-stroke + black
        }
        line(place(corners.at(first)), place(corners.at(second)), stroke: stroke)
      }
    }
    if index == 0 {
      // The cut of the liquid plane through the edges that join corner 7 to the three lower corners.
      let cut-points = (0, 1, 3).map(lower => {
        let share = plane-height-in-part / part-edge
        let (low-x, low-y) = place(lower)
        let (high-x, high-y) = place(7)
        (low-x + (high-x - low-x) * share, low-y + (high-y - low-y) * share)
      })
      let lower-points = (0, 1, 3).map(place)
      for (first, second) in ((0, 1), (1, 2), (0, 2)) {
        line(lower-points.at(first), lower-points.at(second), cut-points.at(second), cut-points.at(first), close: true,
          fill: palette.liquid.transparentize(60%), stroke: guide-stroke + palette.liquid)
      }
      line(..cut-points, close: true, fill: palette.liquid.transparentize(30%), stroke: guide-stroke + palette.liquid)
      let (cut-x, cut-y) = cut-points.at(2)
      content((cut-x + 0.55, cut-y + 0.55), anchor: "south-west", label[clipped piece])
      line((cut-x + 0.55, cut-y + 0.55), cut-points.at(2), stroke: guide-stroke, mark: small-arrow-mark)
    }
    content((origin-x + 0.65, origin-y - 0.2), anchor: "north", label[{#corners.map(str).join(", ")}])
  }
  content((8.15, -0.5), anchor: "north", text(size: inset-label-size, fill: palette.highlight)[the diagonal 0 to 7 is
    in all six])
})
