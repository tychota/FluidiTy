// Figure <fig-particle-fields>: the arrays of each material. A column is one array, a line is one material, and a box
// is an array the material carries. An array every material carries is plain; an extra array, one that only some
// materials carry, is shaded, so the figure shows that a liquid pays nothing for the arrays of snow.

#import "../figure_style.typ": *

#let particle-fields-figure() = figure-canvas({
  import cetz.draw: *

  // The arrays in column order: (name, is extra). The common arrays come first.
  let arrays = (
    ("id", false),
    ("position", false),
    ("position_when_grouped", false),
    ("velocity.for_next_step", false),
    ("fitted_velocity_change", false),
    ("mass", false),
    ("rest_volume", false),
    ("volume_ratio", false),
    ("flags", false),
    ("size_level", false),
    ("merge_wait_passes", true),
    ("ingredient_fractions", true),
    ("springy_deformation", true),
    ("permanent_volume_change", true),
    ("plate_side", true),
  )
  // The materials with the extra arrays each carries. `plate_side` of snow is dashed: only a cuttable snow has it.
  let materials = (
    ("one liquid", ("merge_wait_passes",)),
    ("mixture of N liquids", ("merge_wait_passes", "ingredient_fractions")),
    ("snow", ("springy_deformation", "permanent_volume_change", "plate_side")),
    ("springy solid", ("springy_deformation", "plate_side")),
    ("gas markers", ("merge_wait_passes",)),
  )
  let dashed-extras = (("snow", "plate_side"),)

  let first-x = 3.3
  let spacing = 0.56
  let box-width = 0.44
  let box-height = 0.44
  let top-y = 3.0
  let line-spacing = 0.62
  let column-x(index) = first-x + spacing * index

  // Column names, written upward from just above the first line.
  for (index, (name, _)) in arrays.enumerate() {
    content((column-x(index), top-y + 0.4), angle: 90deg, anchor: "west", code-label(name))
  }

  for (line-index, (material, extras)) in materials.enumerate() {
    let line-y = top-y - line-spacing * line-index
    content((0, line-y), anchor: "west", material)
    for (index, (name, is-extra)) in arrays.enumerate() {
      let carried = not is-extra or extras.contains(name)
      if carried {
        let is-dashed = dashed-extras.contains((material, name))
        let dashed-stroke = (paint: black, thickness: geometry-stroke, dash: "dashed")
        let stroke = if is-dashed { dashed-stroke } else { geometry-stroke + black }
        rect(
          (column-x(index) - box-width / 2, line-y - box-height / 2),
          (column-x(index) + box-width / 2, line-y + box-height / 2),
          radius: 0.08,
          fill: if is-extra { palette.particle.lighten(35%) } else { fill-plain },
          stroke: stroke,
        )
      }
    }
  }

  // The legend under the last line.
  let legend-y = top-y - line-spacing * materials.len() - 0.1
  let extra-fill = palette.particle.lighten(35%)
  rect((0, legend-y - 0.16), (0.32, legend-y + 0.16), radius: 0.06, fill: fill-plain, stroke: geometry-stroke + black)
  content((0.45, legend-y), anchor: "west", [every material])
  rect((3.3, legend-y - 0.16), (3.62, legend-y + 0.16), radius: 0.06, fill: extra-fill, stroke: geometry-stroke + black)
  content((3.75, legend-y), anchor: "west", [only some materials])
})
