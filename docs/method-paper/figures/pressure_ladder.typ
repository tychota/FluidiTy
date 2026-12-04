// Figure <fig-pressure-ladder>: the ladder for a blob of mixed sizes, drawn in a slice. Rung 0 is the cell equations:
// three cells of size level 0 and the four small siblings that fill the fourth place. Rung 1 merges the siblings into
// their big cell first. Rung 2 merges cells whose halved coordinates agree. The arrows between rungs carry the gather
// on the way down and the copy to the members on the way up.

#import "../figure_style.typ": *

#let pressure-ladder-figure() = figure-canvas({
  import cetz.draw: *

  let label = text.with(size: inset-label-size)
  let unit = 1.25
  let panel-step = 4.2
  let sibling-fill(cell) = if cell.at(2) == 1 { fill-emphasis } else { fill-plain }
  let rung-zero = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (2, 2, 1), (3, 2, 1), (2, 3, 1), (3, 3, 1))
  let rung-one = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0))
  let rung-two = ((0, 0, -1),)
  let panels = (
    (rung-zero, [rung 0: the cell equations]),
    (rung-one, [rung 1: siblings merged]),
    (rung-two, [rung 2: halved coordinates merged]),
  )
  for (index, (cells, title)) in panels.enumerate() {
    let origin = (index * panel-step, 0)
    cell-grid(origin, cells, unit: unit, fill-of: sibling-fill, centre-dots: true)
    content((origin.at(0) + unit, -0.2), anchor: "north", align(center, label(title)))
  }
  // The blob's cells all stay in one blob: the outline is the same at every rung.
  for index in range(3) {
    rect((index * panel-step, 0), (index * panel-step + 2 * unit, 2 * unit), fill: none,
      stroke: 1.6 * geometry-stroke + palette.highlight)
  }

  // Between rungs: the gather on the way down, the copy on the way up.
  for index in range(2) {
    let start = index * panel-step + 2 * unit + 0.2
    let finish = (index + 1) * panel-step - 0.2
    coloured-arrow((start, 1.55 * unit), (finish, 1.55 * unit), colour: palette.liquid, small: true)
    coloured-arrow((finish, 0.9 * unit), (start, 0.9 * unit), colour: palette.particle, small: true)
    content(((start + finish) / 2, 1.55 * unit + 0.1), anchor: "south", label[gather])
    content(((start + finish) / 2, 0.9 * unit - 0.1), anchor: "north", label[copy])
  }
  content((2 * panel-step + unit, 2 * unit + 0.15), anchor: "south", label[at most 32 cells: solved directly])
})
