// Figure <fig-merge>: particles of one cell of width 2h, in a slice (z not drawn). The ellipse is one standard
// deviation of the weighted spread of the particles, the circle is what the merge allows: its radius is the square
// root of the room (spread(2h) - spread(h)) / h^2 = 3/4, in widths h. Left panel: the ellipse is inside, the
// particles are merged. Right panel: it reaches outside, the chunk is left for the next pass.

#import "../figure_style.typ": *

#let particle-merge-figure() = figure-canvas({
  import cetz.draw: *

  let allowed-radius = calc.sqrt(0.75)
  let unit = 2.0

  // Draws one panel centred at `centre`: the cell, the allowed circle, the particles and the ellipse of their spread.
  let panel(centre, particles, merged-colour, title) = {
    let (cx, cy) = centre
    let count = particles.len()
    let mean-x = particles.map(p => p.at(0)).sum() / count
    let mean-y = particles.map(p => p.at(1)).sum() / count
    let rel = particles.map(p => (p.at(0) - mean-x, p.at(1) - mean-y))
    let s-xx = rel.map(r => r.at(0) * r.at(0)).sum() / count
    let s-yy = rel.map(r => r.at(1) * r.at(1)).sum() / count
    let s-xy = rel.map(r => r.at(0) * r.at(1)).sum() / count
    // Eigenvalues and turn of the 2 x 2 matrix S.
    let half-trace = (s-xx + s-yy) / 2
    let root = calc.sqrt(calc.pow((s-xx - s-yy) / 2, 2) + s-xy * s-xy)
    let major = calc.sqrt(half-trace + root)
    let minor = calc.sqrt(calc.max(half-trace - root, 0))
    let turn = 0.5 * calc.atan2(s-xx - s-yy, 2 * s-xy)

    rect((cx - unit, cy - unit), (cx + unit, cy + unit), fill: fill-plain, stroke: geometry-stroke + black)
    circle((cx + unit * mean-x, cy + unit * mean-y), radius: unit * allowed-radius, stroke: (
      paint: palette.liquid,
      thickness: geometry-stroke,
      dash: "dashed",
    ))
    group({
      translate((cx + unit * mean-x, cy + unit * mean-y))
      rotate(turn)
      circle((0, 0), radius: (unit * major, unit * minor), stroke: 1.2 * geometry-stroke + merged-colour)
    })
    for p in particles {
      particle-dot((cx + unit * p.at(0), cy + unit * p.at(1)))
    }
    particle-dot((cx + unit * mean-x, cy + unit * mean-y), colour: palette.solid)
    content((cx, cy + unit + 0.4), title)
  }

  panel(
    (2.4, 2.4),
    ((-0.5, -0.2), (0.4, -0.3), (-0.2, 0.45), (0.3, 0.35), (0, -0.4)),
    palette.solid,
    [spread inside: merged],
  )
  panel(
    (8.0, 2.4),
    ((-0.95, -0.4), (0.95, 0.5), (-0.9, 0.8), (0.9, -0.7), (0.95, 0.1), (-0.95, 0)),
    palette.highlight,
    [spread outside: left for the next pass],
  )
  line((0.2, -0.4), (0.9, -0.4), stroke: (paint: palette.liquid, thickness: geometry-stroke, dash: "dashed"))
  content((1.05, -0.4), anchor: "west", [what the merge allows: radius $sqrt(3 \/ 4) space h$])
  line((6.6, -0.4), (7.3, -0.4), stroke: 1.2 * geometry-stroke + black)
  content((7.45, -0.4), anchor: "west", [spread of the particles])
})
