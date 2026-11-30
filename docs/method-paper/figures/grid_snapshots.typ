// Figure <fig-grid-snapshots>: one step of a freely falling particle, as the velocity along the direction of g_grav
// against time. The grid velocity at the particle (solid line) starts at the particle's own velocity v_p, rises by
// g_grav * step_duration while the forces are applied, and stays there through the pressure. The two snapshots are the
// dots: before the forces, where the own motion is 0, and after the pressure, so the rise reaches the particle once.
// The hollow dot is the snapshot the section warns against, saved after gravity, whose own motion would undo the rise.

#import "../figure_style.typ": *

#let grid-snapshots-figure() = figure-canvas({
  import cetz.draw: *
  let label = text.with(size: inset-label-size)
  let low-level = 1.3
  let high-level = 2.9
  let before-forces-x = 2.0
  let after-pressure-x = 6.4
  let rise-start-x = 2.7
  let rise-end-x = 3.9
  let end-x = 8.8
  let grid-colour = palette.liquid.darken(10%)

  // The stages along the time axis.
  let stages = (
    (0.0, before-forces-x, code-label("ParticlesToGrid")),
    (before-forces-x, 4.8, [forces and gravity]),
    (4.8, after-pressure-x, [pressure]),
    (after-pressure-x, end-x, code-label("GridToParticles")),
  )
  for (stage-start, stage-end, stage-name) in stages {
    rect((stage-start, -0.9), (stage-end, -0.3), fill: fill-plain, stroke: guide-stroke + black)
    content(((stage-start + stage-end) / 2, -0.6), text(size: 6.4pt, stage-name))
  }
  coloured-arrow((0, 0), (end-x + 0.3, 0), small: true)
  content((end-x + 0.3, 0.0), anchor: "south-east", padding: 0.06, label[time])
  coloured-arrow((0, 0), (0, 4.4), small: true)
  content((0.0, 4.4), anchor: "south-west", padding: 0.06, label[velocity along $bold(g)_"grav"$])

  // The particle's own velocity and the grid velocity at the particle.
  line((0, low-level), (end-x, low-level), stroke: (paint: black, thickness: guide-stroke, dash: "dashed"))
  line(
    (0, low-level),
    (rise-start-x, low-level),
    (rise-end-x, high-level),
    (end-x, high-level),
    stroke: 1.2 * geometry-stroke + grid-colour,
  )
  content((end-x, low-level), anchor: "west", padding: 0.1, label[$bold(v)_p$])
  content((end-x, high-level), anchor: "west", padding: 0.1, label(align(left)[grid velocity \ at the particle]))

  // The two snapshots.
  line((before-forces-x, 0), (before-forces-x, 3.3), stroke: guide-stroke + black)
  line((after-pressure-x, 0), (after-pressure-x, 3.3), stroke: guide-stroke + black)
  circle((before-forces-x, low-level), radius: 0.1, fill: grid-colour, stroke: none)
  circle((after-pressure-x, high-level), radius: 0.1, fill: grid-colour, stroke: none)
  content((before-forces-x, 3.3), anchor: "south", padding: 0.06, label(align(center)[snapshot before forces \
    $bold(v)_"own" = 0$]))
  content((after-pressure-x, 3.3), anchor: "south", padding: 0.06, label(align(center)[snapshot after pressure \
    $bold(v)_p^"next" = bold(v)_p + bold(g)_"grav" Delta t$]))

  // The rise reaches the particle once.
  dimension-line((7.6, low-level), (7.6, high-level), colour: palette.highlight)
  content((7.6, (low-level + high-level) / 2), anchor: "west", padding: 0.12, text(
    fill: palette.highlight,
    size: inset-label-size,
  )[$bold(g)_"grav" Delta t$, \ counted once])

  // The snapshot the section warns against.
  circle(
    (4.3, high-level),
    radius: 0.1,
    fill: white,
    stroke: guide-stroke + palette.highlight,
  )
  content((5.2, high-level - 0.2), anchor: "north", padding: 0.06, label(align(center)[
    if saved after \ gravity: \ $bold(v)_"own" = -bold(g)_"grav" Delta t$
  ]))
})
