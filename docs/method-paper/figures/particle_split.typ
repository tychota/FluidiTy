// Figure <fig-split>: a particle split into eight. Left panel: a parent at the centre of a cell of width H, the three
// lengths of the offset rule drawn as circles, the eight children at sqrt(3)/4 H (four shown: the other four sit
// behind them in z) and, in grey, the corners at H/4 that would not keep the spread. Right panel: a parent that
// drifted into cells half its width is split where it stands, and the children land in whatever cells are there.

#import "../figure_style.typ": *

#let particle-split-figure() = figure-canvas({
  import cetz.draw: *

  let offset = calc.sqrt(3) / 4
  let child-colour = palette.particle
  let spread-colour = palette.liquid
  let offset-colour = palette.highlight
  let small-spread-colour = palette.solid

  // Left panel: the cell of width H is drawn at scale `unit` and centred at (centre-x, centre-y).
  let unit = 3.6
  let centre-x = 2.2
  let centre-y = 2.6
  let px(x) = centre-x + unit * x
  let py(y) = centre-y + unit * y

  rect((px(-0.5), py(-0.5)), (px(0.5), py(0.5)), fill: fill-plain, stroke: geometry-stroke + black)
  line((px(-0.5), py(0)), (px(0.5), py(0)), stroke: guide-stroke + palette.muted.darken(20%))
  line((px(0), py(-0.5)), (px(0), py(0.5)), stroke: guide-stroke + palette.muted.darken(20%))
  circle((px(0), py(0)), radius: unit * 0.5, stroke: geometry-stroke + spread-colour)
  circle((px(0), py(0)), radius: unit * offset, stroke: (
    paint: offset-colour,
    thickness: geometry-stroke,
    dash: "dashed",
  ))
  circle((px(0), py(0)), radius: unit * 0.25, stroke: (
    paint: small-spread-colour,
    thickness: geometry-stroke,
    dash: "dotted",
  ))

  // The corners at H/4 that the spread does not allow, in grey, and the children at sqrt(3)/4 H.
  for sign-x in (-1, 1) {
    for sign-y in (-1, 1) {
      particle-dot((px(0.25 * sign-x), py(0.25 * sign-y)), colour: palette.muted)
      particle-dot((px(offset * sign-x), py(offset * sign-y)), colour: child-colour)
    }
  }
  particle-dot((px(0), py(0)), colour: palette.solid)
  content((px(0), py(-0.5) - 0.4), [cell of width $H$])

  // The legend of the three circles, under the panel.
  let legend-y = py(-0.5) - 1.1
  let legend-entry(place, colour, dash, body) = {
    let y = legend-y - 0.55 * place
    line((0.2, y), (0.9, y), stroke: (paint: colour, thickness: geometry-stroke, dash: dash))
    content((1.05, y), anchor: "west", body)
  }
  legend-entry(0, spread-colour, none, [reach of the cell's spread: $H \/ 2$])
  legend-entry(1, offset-colour, "dashed", [offset of a child: $sqrt(3) \/ 4 space H$])
  legend-entry(2, small-spread-colour, "dotted", [reach of half a cell's spread: $H \/ 4$])

  // Right panel: one cell of width 1 and four of width 1/2, the parent at (1.3, 0.45) of width 1.
  let cell-unit = 2.5
  let origin-x = 8.1
  let origin-y = py(-0.5) + 0.25
  let qx(x) = origin-x + cell-unit * x
  let qy(y) = origin-y + cell-unit * y

  rect((qx(0), qy(0)), (qx(1), qy(1)), fill: fill-plain, stroke: geometry-stroke + black)
  rect((qx(1), qy(0)), (qx(2), qy(1)), fill: fill-emphasis, stroke: geometry-stroke + black)
  line((qx(1.5), qy(0)), (qx(1.5), qy(1)), stroke: guide-stroke + black)
  line((qx(1), qy(0.5)), (qx(2), qy(0.5)), stroke: guide-stroke + black)
  content((qx(0.5), qy(1) + 0.35), [size level 0])
  content((qx(1.5), qy(1) + 0.35), [size level 1])

  let parent = (1.3, 0.45)
  for sign-x in (-1, 1) {
    for sign-y in (-1, 1) {
      let child = (parent.at(0) + offset * sign-x, parent.at(1) + offset * sign-y)
      coloured-arrow(
        (qx(parent.at(0)), qy(parent.at(1))),
        (qx(child.at(0)) - 0.08 * sign-x, qy(child.at(1)) - 0.08 * sign-y),
        colour: palette.muted.darken(35%),
        stroke-width: guide-stroke,
        small: true,
      )
      particle-dot((qx(child.at(0)), qy(child.at(1))), colour: child-colour)
    }
  }
  particle-dot((qx(parent.at(0)), qy(parent.at(1))), colour: palette.solid)
  content((qx(parent.at(0)) + 0.55, qy(parent.at(1)) - 0.3), text(size: inset-label-size)[parent, size level 0])

  content((px(0), py(0.5) + 0.55), [a parent in a cell of its own width])
  content((qx(1), qy(0) - 0.4), [a parent that drifted into smaller cells])
})
