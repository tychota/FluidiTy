// Figure <fig-viscosity-size-change>: a big cell beside two small cells in the XZ plane (X to the right, Z up), in
// a grid of two columns of big cells and two columns of small cells. The cell centre of the big cell and of the two
// small cells beside it each hold a fitted shear point. A liquid quarter at a corner whose four cells are one size
// keeps an edge shear point (blue); a liquid quarter at a corner where the sizes meet joins the fitted shear point of
// its cell (orange, with a line to the cell's centre). For the big cell, the four face positions the fit picks are
// the faces of the X axis taken in order of squared offset from the centre: the left side (1) and the two small sides
// (2 and 3, which tie in distance). The fourth is the first candidate off the plane of the first three; it lies in a
// neighbouring slice along Y, which is not drawn, so it is only tagged "4" with an arrow out of the drawing.

#import "../figure_style.typ": *

#let viscosity-size-change-figure() = figure-canvas({
  import cetz.draw: *

  let label = text.with(size: inset-label-size)
  let scale-factor = 1.2
  // A point of the slice, in cell widths of the big cell, as a drawing point.
  let at(x, z) = (scale-factor * x, scale-factor * z)
  let edge-fill = palette.liquid.lighten(55%)
  let fitted-fill = palette.particle.lighten(30%)

  // The cells: three lines of two big cells, and six lines of two small cells beside them.
  for column in range(2) {
    for line-index in range(3) {
      rect(
        at(2 * column, 2 * line-index),
        at(2 * column + 2, 2 * line-index + 2),
        fill: fill-plain,
        stroke: guide-stroke + black,
      )
    }
  }
  for column in range(2) {
    for line-index in range(6) {
      rect(
        at(4 + column, line-index),
        at(5 + column, line-index + 1),
        fill: fill-plain,
        stroke: guide-stroke + black,
      )
    }
  }
  // The three cells of the figure: the big cell and the two small cells beside it.
  rect(at(2, 2), at(4, 4), fill: white, stroke: geometry-stroke + black)
  rect(at(4, 2), at(5, 3), fill: white, stroke: geometry-stroke + black)
  rect(at(4, 3), at(5, 4), fill: white, stroke: geometry-stroke + black)

  // The liquid quarters of the three cells: each is a square of half the cell width at a corner. `is-fitted` is
  // true where the sizes meet at that corner.
  let quarters = (
    // Big cell: corners (2, 2) and (2, 4) have four big cells around them, corners (4, 2) and (4, 4) do not.
    (at(2, 2), at(3, 3), false),
    (at(2, 3), at(3, 4), false),
    (at(3, 2), at(4, 3), true),
    (at(3, 3), at(4, 4), true),
    // Lower small cell.
    (at(4, 2), at(4.5, 2.5), true),
    (at(4, 2.5), at(4.5, 3), true),
    (at(4.5, 2), at(5, 2.5), false),
    (at(4.5, 2.5), at(5, 3), false),
    // Upper small cell.
    (at(4, 3), at(4.5, 3.5), true),
    (at(4, 3.5), at(4.5, 4), true),
    (at(4.5, 3), at(5, 3.5), false),
    (at(4.5, 3.5), at(5, 4), false),
  )
  for (first, second, is-fitted) in quarters {
    rect(first, second, fill: if is-fitted { fitted-fill } else { edge-fill }, stroke: guide-stroke + black)
  }
  rect(at(2, 2), at(4, 4), fill: none, stroke: geometry-stroke + black)
  rect(at(4, 2), at(5, 3), fill: none, stroke: geometry-stroke + black)
  rect(at(4, 3), at(5, 4), fill: none, stroke: geometry-stroke + black)

  // The edge shear points: where four cells of one size meet at a corner of one of the three cells.
  for (point-x, point-z) in ((2, 2), (2, 4), (5, 2), (5, 3), (5, 4)) {
    rect(
      (at(point-x, point-z).at(0) - 0.09, at(point-x, point-z).at(1) - 0.09),
      (at(point-x, point-z).at(0) + 0.09, at(point-x, point-z).at(1) + 0.09),
      fill: palette.highlight,
      stroke: 0.5 * geometry-stroke + white,
    )
  }

  // The fitted shear points at the three cell centres, and a line from each fitted quarter to its cell's centre.
  let centres = ((3, 3), (4.5, 2.5), (4.5, 3.5))
  for (first, second, is-fitted) in quarters {
    if is-fitted {
      let quarter-centre = ((first.at(0) + second.at(0)) / 2, (first.at(1) + second.at(1)) / 2)
      let is-in-big-cell = quarter-centre.at(0) < at(4, 0).at(0)
      let is-in-lower-small-cell = quarter-centre.at(1) < at(0, 3).at(1)
      let owner = if is-in-big-cell { 0 } else if is-in-lower-small-cell { 1 } else { 2 }
      let (centre-x, centre-z) = at(..centres.at(owner))
      line(quarter-centre, (centre-x, centre-z), stroke: guide-stroke + palette.solid)
    }
  }
  for centre in centres {
    circle(at(..centre), radius: 0.1, fill: palette.solid, stroke: 0.5 * geometry-stroke + white)
  }

  // The four face positions the fit picks for the big cell, numbered in the order of the picks.
  let pick(point, number, shift) = {
    circle(at(..point), radius: 0.2, fill: white, stroke: 1.4 * geometry-stroke + palette.highlight)
    content(
      (at(..point).at(0) + shift.at(0), at(..point).at(1) + shift.at(1)),
      padding: 0.0,
      text(size: inset-label-size, weight: "bold", fill: palette.highlight, str(number)),
    )
  }
  pick((2, 3), 1, (-0.42, 0.0))
  pick((4, 3.5), 2, (0.0, 0.0))
  pick((4, 2.5), 3, (0.0, 0.0))
  // The fourth position is off the plane: a tag with an arrow out of the drawing, at the left of the big cell.
  line(
    at(1.2, 5.0),
    at(1.2, 5.6),
    stroke: 1.4 * geometry-stroke + palette.highlight,
    mark: (end: ">", fill: palette.highlight),
  )
  content(
    (at(1.2, 5.6).at(0), at(1.2, 5.6).at(1) + 0.25),
    padding: 0.0,
    text(size: inset-label-size, weight: "bold", fill: palette.highlight)[4],
  )

  // The legend.
  let legend-x = 8.1
  let legend-text(point, body) = content(
    point,
    anchor: "west",
    padding: 0.0,
    box(width: 3.3cm, {
      set par(justify: false)
      align(left, label(body))
    }),
  )
  rect((legend-x - 0.2, 6.6 - 0.2), (legend-x + 0.2, 6.6 + 0.2), fill: edge-fill, stroke: guide-stroke + black)
  legend-text((legend-x + 0.5, 6.6), [quarter that keeps an edge shear point (red square) at its corner])
  rect((legend-x - 0.2, 5.2 - 0.2), (legend-x + 0.2, 5.2 + 0.2), fill: fitted-fill, stroke: guide-stroke + black)
  legend-text((legend-x + 0.5, 5.2), [quarter that joins the fitted point of its cell])
  circle((legend-x, 4.0), radius: 0.1, fill: palette.solid, stroke: 0.5 * geometry-stroke + white)
  legend-text((legend-x + 0.5, 4.0), [fitted shear point, at the cell centre])
  circle((legend-x, 2.9), radius: 0.2, fill: white, stroke: 1.4 * geometry-stroke + palette.highlight)
  legend-text((legend-x + 0.5, 2.9), [face positions the fit of the big cell picks, in order of distance; 2 and 3 tie])
  legend-text((legend-x + 0.5, 1.4), [The fourth lies off this plane, in a neighbouring slice along Y (not drawn).])
  coloured-arrow((legend-x - 0.2, -0.2), (legend-x + 0.9, -0.2), small: false)
  coloured-arrow((legend-x - 0.2, -0.2), (legend-x - 0.2, 0.9), small: false)
  content((legend-x + 1.1, -0.2), anchor: "west", padding: 0.04, text(weight: "bold")[X])
  content((legend-x - 0.2, 1.1), anchor: "south", padding: 0.04, text(weight: "bold")[Z])
})
