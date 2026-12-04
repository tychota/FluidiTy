// Figure <fig-face-piece-flow>: a big cell beside four small cells. Left: the big cell's +X side seen from the +X side,
// four face pieces, each with its own flow. Right: a slice, where the big cell and two of the small ones show. Each
// piece carries its own flow and its own pressure_distance, the two parts d_low and d_high measured from the centres;
// the upper small cell touches an air cell, and there the distance ends at the surface, a liquid_share of the way.

#import "../figure_style.typ": *

#let face-piece-flow-figure() = figure-canvas({
  import cetz.draw: *

  let label = text.with(size: inset-label-size)
  let flow-colour = palette.liquid

  // Left: the four pieces of the big side, seen from the +X side, each with an arrow toward the reader.
  let side-width = 2.4
  for quarter-y in (0, 1) {
    for quarter-z in (0, 1) {
      let low = (quarter-y * side-width / 2, quarter-z * side-width / 2)
      let high = (low.at(0) + side-width / 2, low.at(1) + side-width / 2)
      rect(low, high, fill: fill-emphasis, stroke: guide-stroke + palette.highlight)
      let centre = ((low.at(0) + high.at(0)) / 2, (low.at(1) + high.at(1)) / 2)
      circle(centre, radius: 0.16, fill: white, stroke: guide-stroke + flow-colour)
      circle(centre, radius: 0.045, fill: flow-colour, stroke: none)
      content((centre.at(0), centre.at(1) - 0.34), label[flow #(2 * quarter-z + quarter-y + 1)])
    }
  }
  rect((0, 0), (side-width, side-width), stroke: geometry-stroke + black)
  content((side-width / 2, -0.2), anchor: "north", align(center, label[big side seen from +X: \ four pieces]))

  // Right: the slice. One unit is the big cell's width; the small cells are half as wide.
  let unit = 2.4
  let origin = (4.2, 0.0)
  let at(x, y) = (origin.at(0) + unit * x, origin.at(1) + unit * y)
  rect(at(0, 0), at(1, 1), fill: white, stroke: geometry-stroke + black)
  rect(at(1, 0), at(1.5, 0.5), fill: fill-emphasis, stroke: geometry-stroke + black)
  rect(at(1, 0.5), at(1.5, 1), fill: fill-emphasis, stroke: geometry-stroke + black)
  rect(at(1.5, 0.5), at(2, 1), fill: palette.air, stroke: geometry-stroke + black)
  content(at(1.75, 0.9), label[air])
  content(at(0.5, 0.1), label[big cell])
  content(at(1.25, 0.12), label[small])

  // Pressure points at the cell centres, and the flow through each piece.
  for centre in ((0.5, 0.5), (1.25, 0.25), (1.25, 0.75)) {
    circle(at(..centre), radius: 0.05, fill: black, stroke: none)
  }
  for height in (0.25, 0.75) {
    coloured-arrow(at(0.6, height), at(1.2, height), colour: flow-colour, small: true)
  }
  content(at(0.8, 0.29), anchor: "south", label[flow])
  content(at(0.8, 0.79), anchor: "south", label[flow])

  // The liquid surface inside the air cell: the air-end piece's pressure_distance runs along its flow, ending there.
  let liquid-share = 0.6
  let surface-x = 1.25 + liquid-share * 0.5
  line(at(surface-x, 0.5), at(surface-x, 1), stroke: (
    paint: palette.liquid,
    thickness: 1.4 * geometry-stroke,
    dash: "dashed",
  ))
  content(at(surface-x, 1.02), anchor: "south", padding: 0.05, text(fill: palette.liquid.darken(25%),
    size: inset-label-size)[liquid surface])
  coloured-arrow(at(1.3, 0.75), at(1.48, 0.75), colour: flow-colour, small: true)
  line(at(1.25, 0.75), at(1.25, 0.6), stroke: (paint: gray, thickness: guide-stroke, dash: "dotted"))
  line(at(surface-x, 0.75), at(surface-x, 0.6), stroke: (paint: gray, thickness: guide-stroke, dash: "dotted"))
  dimension-line(at(1.25, 0.62), at(surface-x, 0.62), colour: palette.highlight)
  content(at(2.0, 0.62), anchor: "west", padding: 0.1, text(fill: palette.highlight,
    size: inset-label-size)[#code-label[pressure_distance] = \
    #code-label[liquid_share] \u{00D7} #code-label[center_distance]])

  // The two parts of the lower piece's pressure_distance, measured along the +X axis below the cells.
  let dimension-height = -0.18
  for x in (0.5, 1.0, 1.25) {
    line(at(x, 0.25), at(x, dimension-height - 0.04), stroke: (paint: gray, thickness: guide-stroke, dash: "dotted"))
  }
  dimension-line(at(0.5, dimension-height), at(1.0, dimension-height), colour: palette.highlight)
  dimension-line(at(1.0, dimension-height), at(1.25, dimension-height), colour: palette.highlight)
  content(at(0.75, dimension-height), anchor: "north", padding: 0.05, text(fill: palette.highlight,
    size: inset-label-size)[$d_"low"$])
  content(at(1.125, dimension-height), anchor: "north", padding: 0.05, text(fill: palette.highlight,
    size: inset-label-size)[$d_"high"$])
  content(at(0.75, -0.5), anchor: "north", label[#code-label[pressure_distance] = $d_"low" + d_"high"$])
})
