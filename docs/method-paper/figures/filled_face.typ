// Figure <fig-filled-face>: one X face filled for a particle on the other side of a plate, in a vertical slice (X to
// the right, Z up). The face f lies left of the plate, so the particle on the right cannot read it directly. Its
// source faces for the right side, the filled dots inside the dashed circle of radius 2 cell widths, give a fit, and
// the fitted velocity vector at f is then corrected: the part along the plate's normal n is removed, leaving the
// motion along the plate. Faces that are not sources for this side are grey.

#import "../figure_style.typ": *

#let filled-face-figure() = figure-canvas({
  import cetz.draw: *
  let label = text.with(size: inset-label-size)
  let unit = 1.1
  let origin = (0, 0)
  let cell-count-x = 6
  let cell-count-y = 4
  let plate-x = 2.35
  let face-centre = (2.0, 1.5)
  let particle-position = (3.6, 2.45)
  let to-drawing(point) = cell-grid-point(origin, unit, point)
  let cells = range(cell-count-y).map(y => range(cell-count-x).map(x => (x, y, 0))).flatten().chunks(3)
  cell-grid(origin, cells, unit: unit)

  // Every X face: a source when it is on the particle's side of the plate and within 2 cell widths of f.
  for face-x in range(0, cell-count-x + 1) {
    for face-y in range(0, cell-count-y).map(index => index + 0.5) {
      let offset-x = face-x - face-centre.at(0)
      let offset-y = face-y - face-centre.at(1)
      let is-on-particle-side = face-x > plate-x
      let is-within-radius = offset-x * offset-x + offset-y * offset-y <= 4.0
      let is-source = is-on-particle-side and is-within-radius
      let is-face-f = face-x == face-centre.at(0) and face-y == face-centre.at(1)
      if is-source {
        circle(to-drawing((face-x, face-y)), radius: 0.1, fill: palette.liquid, stroke: none)
      } else if not is-face-f {
        circle(to-drawing((face-x, face-y)), radius: 0.05, fill: palette.muted, stroke: none)
      }
    }
  }

  // The radius 2 circle around f, and the plate.
  circle(
    to-drawing(face-centre),
    radius: 2.0 * unit,
    stroke: (paint: palette.liquid, thickness: guide-stroke, dash: "dashed"),
  )
  line(
    to-drawing((plate-x, -0.1)),
    to-drawing((plate-x, cell-count-y + 0.1)),
    stroke: 2.2 * geometry-stroke + palette.solid,
  )
  content(to-drawing((plate-x, cell-count-y + 0.1)), anchor: "south", padding: 0.06, label[plate])

  // The particle reads f through the filled value.
  line(
    to-drawing(particle-position),
    to-drawing(face-centre),
    stroke: (paint: black, thickness: guide-stroke, dash: "dotted"),
  )
  particle-dot(to-drawing(particle-position))
  content(to-drawing(particle-position), anchor: "south-west", padding: 0.1, label[particle])

  // The face f: the fitted velocity, the normal and the corrected velocity.
  let (face-x, face-y) = to-drawing(face-centre)
  circle((face-x, face-y), radius: 0.1, fill: white, stroke: geometry-stroke + palette.liquid)
  content((face-x, face-y), anchor: "south-east", padding: 0.1, label[face _f_])
  // The fitted velocity is (1.0, -0.7) in drawing units. The correction removes its part along the plate's normal
  // (the x direction, plate at rest), so the corrected velocity is (0, -0.7): it keeps the downward part and loses
  // the sideways part.
  coloured-arrow((face-x, face-y), (face-x + 1.0, face-y - 0.7), colour: palette.liquid, small: true)
  content(
    (face-x + 1.0, face-y - 0.7),
    anchor: "west",
    padding: 0.08,
    frame: "rect",
    fill: white,
    stroke: none,
    label[fitted $bold(v)$],
  )
  coloured-arrow((face-x, face-y), (face-x, face-y - 0.7), colour: black, small: true)
  content(
    (face-x, face-y - 0.7),
    anchor: "north",
    padding: 0.08,
    frame: "rect",
    fill: white,
    stroke: none,
    label[corrected],
  )
  coloured-arrow(
    (to-drawing((plate-x, 3.5)).at(0), to-drawing((plate-x, 3.5)).at(1)),
    (to-drawing((plate-x, 3.5)).at(0) + 0.6, to-drawing((plate-x, 3.5)).at(1)),
    colour: palette.highlight,
    small: true,
  )
  content(
    (to-drawing((plate-x, 3.5)).at(0) + 0.6, to-drawing((plate-x, 3.5)).at(1)),
    anchor: "west",
    padding: 0.06,
    text(fill: palette.highlight, size: inset-label-size, $bold(n)$),
  )

  // Legend, to the right of the cells.
  let legend-x = 6.4 * unit
  circle((legend-x, 3.7 * unit), radius: 0.1, fill: palette.liquid, stroke: none)
  content((legend-x + 0.2, 3.7 * unit), anchor: "west", padding: 0.0, label[source face of the particle's side])
  circle((legend-x, 3.3 * unit), radius: 0.05, fill: palette.muted, stroke: none)
  content((legend-x + 0.2, 3.3 * unit), anchor: "west", padding: 0.0, label[other face])
})
