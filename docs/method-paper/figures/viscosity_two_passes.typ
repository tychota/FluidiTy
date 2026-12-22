// Figure <fig-viscosity-two-passes>: the two gathers that apply the operator. Top: the face velocities. Middle: the
// rate points. Bottom: the drag on each face. The first gather (blue arrows, upward) gives each rate point the sum
// over its faces; the second gather (red arrows, downward) gives each face the sum over its rate points. A small
// number on an arrow is the place of that term in the sum, which is fixed: by face for a rate point, by rate point
// for a face. The faces and rate points are a made-up case, the same links in both gathers.

#import "../figure_style.typ": *

#let viscosity-two-passes-figure() = figure-canvas({
  import cetz.draw: *

  let label = text.with(size: inset-label-size)
  let face-x = (1.2, 3.9, 6.6, 9.3)
  let point-x = (2.55, 5.25, 7.95)
  let top-height = 6.0
  let middle-height = 3.0
  let bottom-height = 0.0
  // The faces each rate point reads, in face order; the same pairs, read the other way, give the rate points of
  // each face in rate point order.
  let reads = ((0, 1), (1, 2, 3), (2, 3))

  let order-number(point, number, colour) = {
    circle(point, radius: 0.16, fill: white, stroke: guide-stroke + colour)
    content(point, padding: 0.0, text(size: inset-label-size, str(number)))
  }

  for (index, centre-x) in face-x.enumerate() {
    labelled-box("up-" + str(index), (centre-x, top-height), 1.7, 0.9, label[velocity \ of face #index])
    labelled-box(
      "down-" + str(index),
      (centre-x, bottom-height),
      1.7,
      0.9,
      label[drag on \ face #index],
      box-fill: fill-emphasis,
    )
  }
  for (index, centre-x) in point-x.enumerate() {
    labelled-box(
      "point-" + str(index),
      (centre-x, middle-height),
      2.1,
      0.9,
      label[rate point #index \ times its weight],
      box-fill: white,
    )
  }

  // Gather 1: each rate point reads its faces, ascending by face.
  for (point-index, faces) in reads.enumerate() {
    for (place, face-index) in faces.enumerate() {
      let from = "up-" + str(face-index) + ".south"
      let to = "point-" + str(point-index) + ".north"
      coloured-arrow(from, to, colour: palette.liquid, stroke-width: geometry-stroke, small: true)
      let start = (face-x.at(face-index), top-height - 0.45)
      let end = (point-x.at(point-index), middle-height + 0.45)
      let share = 0.7
      order-number(
        (start.at(0) + (end.at(0) - start.at(0)) * share, start.at(1) + (end.at(1) - start.at(1)) * share),
        place + 1,
        palette.liquid,
      )
    }
  }

  // Gather 2: each face reads the rate points that read it, ascending by rate point.
  for face-index in range(4) {
    let readers = reads.enumerate().filter(entry => entry.at(1).contains(face-index)).map(entry => entry.at(0))
    for (place, point-index) in readers.enumerate() {
      let from = "point-" + str(point-index) + ".south"
      let to = "down-" + str(face-index) + ".north"
      coloured-arrow(from, to, colour: palette.highlight, stroke-width: geometry-stroke, small: true)
      let start = (point-x.at(point-index), middle-height - 0.45)
      let end = (face-x.at(face-index), bottom-height + 0.45)
      let share = 0.7
      order-number(
        (start.at(0) + (end.at(0) - start.at(0)) * share, start.at(1) + (end.at(1) - start.at(1)) * share),
        place + 1,
        palette.highlight,
      )
    }
  }

  // The names of the two gathers.
  let gather-name(height, colour, body) = content(
    (10.9, height),
    anchor: "west",
    padding: 0.0,
    box(width: 3.0cm, {
      set par(justify: false)
      align(left, text(size: inset-label-size, fill: colour, body))
    }),
  )
  gather-name(4.5, palette.liquid.darken(25%))[first gather: each rate point sums its faces, in face order]
  gather-name(1.5, palette.highlight)[second gather: each face sums its rate points, in rate point order]
})
