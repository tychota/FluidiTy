// Figure <fig-solve-batches>: one iteration of the conjugate gradient method over three solve batches. Each sweep
// loads the batches in order, so the layer of boxes of sweep A, B, C or D goes from batch 1 to batch 3. Between
// sweeps B and C the rungs from 1 up are on the processor and need no copy. Every box is loaded to the processor and
// written back.

#import "../figure_style.typ": *

#let solve-batches-figure() = figure-canvas({
  import cetz.draw: *

  let label = text.with(size: inset-label-size)
  let box-width = 1.35
  let box-height = 0.7
  let layer-step = 1.15
  let first-batch-x = 2.2
  let batch-step = 1.85
  let sweeps = (
    ([A], [update pressure and error], 4.6),
    ([B], [pass down at rung 0, gather to rung 1], 3.2),
    ([rungs], [rungs from 1 up: whole on the processor], 1.9),
    ([C], [spread from rung 1, pass up], 0.5),
    ([D], [direction and the part of the product], -0.9),
  )
  for (name, what, y) in sweeps {
    if name == [rungs] {
      rect((first-batch-x - box-width / 2, y - box-height / 2), (first-batch-x + 2 * batch-step + box-width / 2,
        y + box-height / 2), fill: fill-plain, stroke: (paint: black, thickness: geometry-stroke, dash: "dashed"))
      content((first-batch-x + batch-step, y), label[no copy])
    } else {
      content((0.5, y), text(weight: "bold", size: label-size, name))
      for batch in range(3) {
        let x = first-batch-x + batch * batch-step
        rect((x - box-width / 2, y - box-height / 2), (x + box-width / 2, y + box-height / 2), radius: 0.12,
          fill: fill-emphasis, stroke: geometry-stroke + black)
        content((x, y), label[batch #(batch + 1)])
        if batch < 2 {
          coloured-arrow((x + box-width / 2, y), (x + batch-step - box-width / 2, y), colour: black, small: true)
        }
      }
    }
    content((first-batch-x + 2 * batch-step + box-width / 2 + 0.2, y), anchor: "west", align(left, label(what)))
  }

  // Between sweeps, the next sweep waits for the totals of the one before.
  for y in (3.9, -0.2) {
    content((first-batch-x + batch-step, y), label[totals of the sweep, on the processor])
  }

  // The copies of one box: written in and read back, and the size per block.
  let copy-x = first-batch-x + batch-step
  coloured-arrow((copy-x - 0.3, 5.85), (copy-x - 0.3, 5.1), colour: palette.liquid, small: true)
  coloured-arrow((copy-x + 0.3, 5.1), (copy-x + 0.3, 5.85), colour: palette.particle, small: true)
  content((copy-x, 5.95), anchor: "south", label[write in, read back: about 16 kB per full block])
  content((0.5, 5.95), anchor: "south", label[sweep])
})
