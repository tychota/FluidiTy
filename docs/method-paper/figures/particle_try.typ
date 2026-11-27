// Figure <fig-particle-try>: the two buffers of three arrays through one try. `position` is changed twice: the first
// change reads the committed buffer and writes the other, the second reads and writes that other buffer in place.
// `velocity.for_next_step` is changed once, by the second stage. `mass` is not changed, so it keeps its buffers.
// A box marked C holds the committed values, a box marked T holds the try's values, an empty box is not in use.

#import "../figure_style.typ": *

#let particle-try-figure() = figure-canvas({
  import cetz.draw: *

  let arrays = ("position", "velocity.for_next_step", "mass")
  // The phases, left to right.
  let phases = (
    [after `BuildTry`],
    [after stage 1],
    [after stage 2],
    [after `CommitTry`],
  )
  // For each array and phase: the marks of buffer 0 and buffer 1, "C" committed, "T" try, "" not in use.
  let marks = (
    (("C", ""), ("C", "T"), ("C", "T"), ("", "C")),
    (("C", ""), ("C", ""), ("C", "T"), ("", "C")),
    (("C", ""), ("C", ""), ("C", ""), ("C", "")),
  )
  let box-width = 0.8
  let box-height = 0.55
  let pair-spacing = 0.95
  let phase-spacing = 2.15
  let first-x = 4.0
  let top-y = 3.0
  let line-spacing = 1.15
  let pair-x(phase) = first-x + phase-spacing * phase

  for (phase, name) in phases.enumerate() {
    content((pair-x(phase) + pair-spacing / 2, top-y + 0.85), align(center, box(width: 1.9cm, name)))
  }

  for (array-index, array) in arrays.enumerate() {
    let line-y = top-y - line-spacing * array-index
    content((0, line-y), anchor: "west", code-label(array))
    for phase in range(phases.len()) {
      for buffer in range(2) {
        let mark = marks.at(array-index).at(phase).at(buffer)
        let fill = if mark == "C" { fill-plain } else if mark == "T" { fill-emphasis } else { white }
        let name = "buffer-" + str(array-index) + "-" + str(phase) + "-" + str(buffer)
        labelled-box(name, (pair-x(phase) + pair-spacing * buffer, line-y), box-width, box-height, box-fill: fill)[
          #text(weight: "bold")[#mark]
        ]
      }
    }
  }

  // Changes: an arrow from the committed buffer to the buffer the change writes; a second change reads and writes
  // the same buffer, so it has no arrow, only the words "read = write".
  // The arrow of a first change, drawn in the phase that shows the change.
  let first-change(array-index, phase) = {
    let name = "buffer-" + str(array-index) + "-" + str(phase)
    line(
      name + "-0.east",
      name + "-1.west",
      stroke: guide-stroke + palette.highlight,
      mark: coloured-mark(palette.highlight, small: true),
    )
  }
  first-change(0, 1)
  first-change(1, 2)
  content(
    (pair-x(2) + pair-spacing / 2, top-y - box-height / 2 - 0.08),
    anchor: "north",
    padding: 0.08,
    text(fill: palette.highlight, size: inset-label-size)[read = write],
  )
  content(
    (pair-x(1) + pair-spacing / 2, top-y - box-height / 2 - 0.08),
    anchor: "north",
    padding: 0.08,
    text(fill: palette.highlight, size: inset-label-size)[read C, write T],
  )

  // The flip of the changed arrays at commit, and the unchanged one that stays.
  content(
    (pair-x(3) + pair-spacing / 2, top-y - line-spacing * 2 - 0.6),
    anchor: "north",
    text(size: inset-label-size)[`mass`: no flip],
  )
})
