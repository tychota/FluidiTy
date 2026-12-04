// Figure <fig-air-pockets>: a section of a sparse grid with the three classes of air pocket and the missing block that
// makes an opening lead nowhere known. The map below lists each place: L liquid, A air, S solid, . a block that does
// not exist. The enclosed bubble is surrounded by liquid; the vented pocket reaches the sky through the top layer;
// the right pocket opens into a missing block that touches a solid, so no flood from the open top reaches it.

#import "../figure_style.typ": *

#let air-pockets-figure() = figure-canvas({
  import cetz.draw: *

  let label = text.with(size: inset-label-size)
  let unit = 0.95
  let map = (
    "AAAAAAAAAA",
    "AAASSSSSSS",
    "AAALLLAA..",
    "AAALALAA..",
    "LLLLLLSSSS",
    "LLLLLLSSSS",
  )
  let cell-count-x = 10
  let cell-count-y = map.len()
  let at(x, y) = (unit * x, unit * y)
  let pocket-colour = palette.air.darken(8%)

  for (line-index, text-line) in map.enumerate() {
    let y = cell-count-y - 1 - line-index
    for x in range(cell-count-x) {
      let kind = text-line.at(x)
      if kind != "." {
        let cell-fill = if kind == "L" {
          palette.liquid.lighten(55%)
        } else if kind == "S" {
          palette.solid.lighten(55%)
        } else {
          palette.air
        }
        rect(at(x, y), at(x + 1, y + 1), fill: cell-fill, stroke: guide-stroke + black)
      }
    }
  }

  // The missing block: two cells wide and two high, dashed.
  rect(at(8, 2), at(10, 4), fill: none, stroke: (paint: black, thickness: geometry-stroke, dash: "dashed"))
  content(at(9, 3), align(center, label[missing \ block]))

  // The class of each pocket.
  content(at(1.5, 3.0), align(center, label[*vented*: its opening \ reaches the sky]), frame: "rect", fill: palette.air,
    stroke: none, padding: 0.05)
  content(at(6.9, 3.0), align(center, label[*unknown* \ *frontier*]), frame: "rect", fill: palette.air, stroke: none,
    padding: 0.05)
  content(at(4.5, 1.5), align(center, label[*enclosed*]), frame: "rect", fill: palette.liquid.lighten(55%),
    stroke: none,
    padding: 0.05)
  line(at(4.5, 1.8), at(4.5, 2.05), stroke: guide-stroke, mark: small-arrow-mark)
  content(at(8.5, 4.5), label[solid], frame: "rect", fill: palette.solid.lighten(55%), stroke: none, padding: 0.03)
  content(at(1.5, 0.5), label[liquid])

  // The sky above the top layer, and the arrows of the openings.
  content(at(5, 6.45), anchor: "south", label[atmosphere])
  for x in (1.5, 4.5, 7.5) {
    coloured-arrow(at(x, 6.05), at(x, 6.4), colour: palette.liquid, small: true)
  }
  coloured-arrow(at(7.9, 3.0), at(8.15, 3.0), colour: palette.highlight, small: true)
  content(at(9, -0.1), anchor: "north", align(center, label[the missing block touches a solid: \
    no flood from the open top reaches it]))
})
