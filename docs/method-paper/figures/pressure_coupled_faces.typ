// Figure <fig-coupled-faces>: a column of liquid cells under a layer of snow, and beside it a pocket of sealed gas
// drawn as one extra node. The snow's faces are two-point terms between the liquid cell below and the cell above,
// with a material_face_weight; the gas node is joined to the liquid cells around the pocket by their
// flow_per_pressure. Both are unknowns of the same solve.

#import "../figure_style.typ": *

#let coupled-faces-figure() = figure-canvas({
  import cetz.draw: *

  let label = text.with(size: inset-label-size)
  let unit = 1.1
  let at(x, y) = (unit * x, unit * y)
  let liquid-fill = palette.liquid.lighten(55%)

  // The liquid, three cells wide and three high, with the gas pocket in the middle cell; the snow layer above.
  for x in range(3) {
    for y in range(3) {
      let is-pocket = x == 1 and y == 1
      rect(at(x, y), at(x + 1, y + 1), fill: if is-pocket { palette.air } else { liquid-fill },
        stroke: guide-stroke + black)
      circle(at(x + 0.5, y + 0.5), radius: 0.05, fill: black, stroke: none)
    }
    rect(at(x, 3), at(x + 1, 4), fill: fill-emphasis, stroke: guide-stroke + black)
  }
  content(at(1.5, 4.2), anchor: "south", label[snow layer: a blocking material])
  content(at(0.5, -0.12), anchor: "north", label[liquid column])
  content(at(1.5, 1.08), anchor: "south", label[gas])

  // The snow's faces: a flow through the blocked area, and one weight between the two ends.
  for x in range(3) {
    coloured-arrow(at(x + 0.5, 3.35), at(x + 0.5, 2.65), colour: palette.particle.darken(25%), small: true)
  }
  content(at(3.2, 3.0), anchor: "west", align(left, label[#code-label[material_face_weight] \ between the cell \
    below and the cell above]))

  // The pocket's connections to the liquid around it, and the extra node.
  let node-point = at(6.6, 1.5)
  for (from, to) in (((1, 1.5), (0.8, 1.5)), ((2, 1.5), (2.2, 1.5)), ((1.5, 1), (1.5, 0.8)), ((1.5, 2), (1.5, 2.2))) {
    coloured-arrow(at(..from), at(..to), colour: palette.liquid, small: true)
  }
  line(at(2.0, 1.25), node-point, stroke: (paint: gray, thickness: guide-stroke, dash: "dotted"))
  circle(node-point, radius: 0.5, fill: palette.air, stroke: geometry-stroke + black, name: "gas-node")
  content("gas-node.center", label[$p_"gas"$])
  content((node-point.at(0), node-point.at(1) - 0.7), anchor: "north", align(center, label[one extra node: \
    the sealed gas pocket]))
  content(at(4.55, 1.5), anchor: "south", padding: 0.1, align(center, label[#code-label[flow_per_pressure] \
    to the cells around]))
})
