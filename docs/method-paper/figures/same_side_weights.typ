// Figure <fig-same-side-weights>: one particle beside a thin plate and its nearby faces on the three face sets, in a
// vertical slice (X to the right, Z up) drawn as three panels, one for each face set. A face is a dot at the middle of
// its side: an X face on a vertical side, a Z face on a horizontal side, and a Y face, whose side is square to the
// page, seen end on at the middle of a cell. The faces on the particle's side of the plate are kept and each is a dot
// whose area is its scaled weight; the faces across the plate are left out (hollow, grey). The arrow is the mean
// offset m of <eq-same-side-weights> over the kept faces. Every number is computed here from the weight curve, in two
// dimensions, where a face's offset along the page's depth is taken as 0.

#import "../figure_style.typ": *

// The weight curve of <eq:weight-curve>, in cell widths.
#let weight-curve(distance) = {
  let size = calc.abs(distance)
  if size < 0.5 { 0.75 - size * size } else if size < 1.5 { (1.5 - size) * (1.5 - size) / 2 } else { 0 }
}

// The face centres of a face set that a particle at `position` can reach, with cells one unit wide. The X faces sit
// at whole x and half y, the Z faces at half x and whole y, and the Y faces, seen end on, at half x and half y.
#let face-centres(face-set, position) = {
  let whole-values = range(0, 6)
  let half-values = range(0, 5).map(index => index + 0.5)
  let x-values = if face-set == "x" { whole-values } else { half-values }
  let y-values = if face-set == "z" { range(0, 5) } else { range(0, 4).map(index => index + 0.5) }
  let centres = ()
  for centre-x in x-values {
    for centre-y in y-values {
      let reaches-x = calc.abs(centre-x - position.at(0)) < 1.5
      let reaches-y = calc.abs(centre-y - position.at(1)) < 1.5
      if reaches-x and reaches-y {
        centres.push((centre-x, centre-y))
      }
    }
  }
  centres
}

// Draws one panel at `origin`: the cells, the plate, the faces of `face-set`, the particle and the mean offset arrow.
#let draw-same-side-panel(origin, face-set, title) = {
  import cetz.draw: *
  let unit = 0.82
  let cell-count-x = 5
  let cell-count-y = 4
  let position = (2.1, 1.7)
  let plate-x = 1.8
  let offset-scale = 3.0
  let to-drawing(point) = cell-grid-point(origin, unit, point)
  let cells = range(cell-count-y).map(y => range(cell-count-x).map(x => (x, y, 0))).flatten().chunks(3)
  cell-grid(origin, cells, unit: unit)

  let candidates = face-centres(face-set, position)
  let is-kept(centre) = centre.at(0) > plate-x
  let kept = candidates.filter(is-kept)
  let left-out = candidates.filter(centre => not is-kept(centre))
  let raw-weights = kept.map(centre => {
    weight-curve(centre.at(0) - position.at(0)) * weight-curve(centre.at(1) - position.at(1))
  })
  let weight-sum = raw-weights.sum()
  let mean-offset = (0, 1).map(axis => {
    kept
      .zip(raw-weights)
      .map(((centre, raw-weight)) => raw-weight / weight-sum * (centre.at(axis) - position.at(axis)))
      .sum()
  })

  for centre in left-out {
    circle(to-drawing(centre), radius: 0.07, fill: white, stroke: guide-stroke + palette.muted.darken(35%))
  }
  for (centre, raw-weight) in kept.zip(raw-weights) {
    let dot-radius = 0.4 * calc.sqrt(raw-weight / weight-sum)
    circle(to-drawing(centre), radius: dot-radius, fill: palette.liquid, stroke: none)
  }
  line(
    to-drawing((plate-x, -0.1)),
    to-drawing((plate-x, cell-count-y + 0.1)),
    stroke: 2.2 * geometry-stroke + palette.solid,
  )
  // The offset is small, so the arrow is drawn `offset-scale` times larger; the caption says so.
  let mean-point = (
    position.at(0) + offset-scale * mean-offset.at(0),
    position.at(1) + offset-scale * mean-offset.at(1),
  )
  // A white underlay keeps the arrow readable where it crosses a dot.
  line(to-drawing(position), to-drawing(mean-point), stroke: 3.0 * geometry-stroke + white)
  coloured-arrow(to-drawing(position), to-drawing(mean-point), colour: palette.highlight, small: true)
  particle-dot(to-drawing(position))
  // The label stays off the dots: a key under the panel title names the arrow.
  let (key-x, key-y) = to-drawing((cell-count-x * 0.5, -0.12))
  let key-height = key-y - 0.6
  coloured-arrow((key-x - 0.35, key-height), (key-x + 0.05, key-height), colour: palette.highlight, small: true)
  content(
    (key-x + 0.05, key-height),
    anchor: "west",
    padding: 0.08,
    text(fill: palette.highlight, size: inset-label-size, $bold(m)$),
  )
  content(to-drawing((plate-x, cell-count-y + 0.1)), anchor: "south", text(size: inset-label-size)[plate])
  content(to-drawing((cell-count-x / 2, -0.12)), anchor: "north", text(size: inset-label-size, title))
}

#let same-side-weights-figure() = figure-canvas({
  import cetz.draw: *
  draw-same-side-panel((0, 0.6), "x", [X faces])
  draw-same-side-panel((4.35, 0.6), "y", [Y faces, seen end on])
  draw-same-side-panel((8.7, 0.6), "z", [Z faces])
})
