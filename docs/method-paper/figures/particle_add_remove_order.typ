// Figure <fig-particle-add-remove-order>: two consecutive steps on a time line, left to right. Stage 1 adds and
// removes, stage 2 groups: the waiting particles come in and the removed ones are dropped, so removal marks may exist
// only from stage 1 to stage 2 (the red bracket). In stage 16 one particle ends beyond the open top side, drawn as a
// dot past the dashed edge of a small box. The commit of stage 20 holds it; the next step removes it in its stage 1
// and drops it in its stage 2.

#import "../figure_style.typ": *

#let particle-add-remove-order-figure() = figure-canvas({
  import cetz.draw: *

  let box-width = 1.35
  let box-height = 0.55
  let spacing = 1.6
  // Extra room between the two steps.
  let step-break = 0.3
  let first-x = 0.68
  let stage-x(index) = first-x + spacing * index + if index >= 5 { step-break } else { 0 }
  let text-width = 1.46cm
  // A short label in a narrow column: left to right, centred, never justified or hyphenated.
  let narrow(body, size: label-size) = align(center, box(width: text-width, {
    set par(justify: false)
    set text(hyphenate: false, size: size)
    body
  }))

  // Per stage: the number in the box, the name above it, the words below it.
  let stages = (
    ([1], [add, remove], [open sides, outlet, gas markers]),
    ([2], [group], [waiting in, removed dropped]),
    ([3–15], [other stages], []),
    ([16], [move], []),
    ([20], [commit], [nothing waits, no mark]),
    ([1], [add, remove], [removes the particle]),
    ([2], [group], [drops it]),
  )

  // The time line, under the boxes.
  line(
    (0, 0),
    (stage-x(6) + box-width / 2 + 0.25, 0),
    stroke: geometry-stroke + black,
    mark: arrow-mark,
  )

  for (index, (number, name, detail)) in stages.enumerate() {
    let name-id = "stage-" + str(index)
    labelled-box(
      name-id,
      (stage-x(index), 0),
      box-width,
      box-height,
      text(weight: "bold", number),
      box-fill: if index == 0 or index == 1 or index == 5 or index == 6 { fill-emphasis } else { fill-plain },
    )
    content((stage-x(index), 0.75), narrow(name))
    if detail != [] {
      content(
        (stage-x(index), -0.5),
        anchor: "north",
        narrow(detail, size: inset-label-size),
      )
    }
  }

  // Step titles: a thin span over each step's boxes.
  let span(first, last, title) = {
    let left = stage-x(first) - box-width / 2
    let right = stage-x(last) + box-width / 2
    line((left, 2.3), (right, 2.3), stroke: guide-stroke + black)
    line((left, 2.3), (left, 2.15), stroke: guide-stroke + black)
    line((right, 2.3), (right, 2.15), stroke: guide-stroke + black)
    content(((left + right) / 2, 2.3), anchor: "south", padding: 0.08, text(weight: "bold", title))
  }
  span(0, 4, [step n])
  span(5, 6, [step n + 1])

  // Removal marks may exist from stage 1 to stage 2 of each step, and nowhere else.
  let marks-span(first, last) = {
    let left = stage-x(first) - box-width / 2
    let right = stage-x(last) + box-width / 2
    line((left, 1.5), (right, 1.5), stroke: 1.2 * geometry-stroke + palette.highlight)
    line((left, 1.5), (left, 1.35), stroke: 1.2 * geometry-stroke + palette.highlight)
    line((right, 1.5), (right, 1.35), stroke: 1.2 * geometry-stroke + palette.highlight)
    content(
      ((left + right) / 2, 1.5),
      anchor: "south",
      padding: 0.06,
      text(fill: palette.highlight, size: inset-label-size)[removal marks],
    )
  }
  marks-span(0, 1)
  marks-span(5, 6)

  // Stage 16: a small box with a dashed open top side, and a particle that ended beyond it.
  let move-x = stage-x(3)
  let sketch-half = 0.55
  line(
    (move-x - sketch-half, -1.1),
    (move-x - sketch-half, -1.75),
    (move-x + sketch-half, -1.75),
    (move-x + sketch-half, -1.1),
    stroke: geometry-stroke + black,
  )
  line(
    (move-x - sketch-half, -1.1),
    (move-x + sketch-half, -1.1),
    stroke: (paint: black, thickness: geometry-stroke, dash: "dashed"),
  )
  particle-dot((move-x, -0.8))
  content(
    (move-x, -1.9),
    anchor: "north",
    narrow([ends beyond the open top side], size: inset-label-size),
  )
})
