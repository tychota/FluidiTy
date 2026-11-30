# Rebuild progress estimate, 2026-11-29

How much of the whole rebuild was done when the particles module had Tasks 1 to 13 of 24 built. The estimate weighs
functional complexity, not task counts.

Result: **33.6 % overall, 25.6 % of the code.** Engineering work (designs and plans) earns credit by how many papers
it covers.

Published page: https://claude.ai/artifact/5jWA3R12E9aNFbaG7EZeE5 (a copy is `rebuild-complexity.html`).

## Files

- `framework.md`: the shared scoring rule for the first pass (functions per module, scored
  S = C x (1+(K-1)/2) x (1+(F-1)/4) x (1+(P-1)/4), plus the engineering credit).
- `groupA.md` / `.json`: foundation, 01 contact, 01b mesh solids, 02 grid, 03 particles, 04 transfer.
- `groupB.md` / `.json`: 05 pressure, 06 viscosity, 07 materials, 08 solids, 09 gas, 15 sand.
- `groupC.md` / `.json`: 10 step, 11 cell resize and batches, 12 IO and CLI, 13 surface, foam and spray, 14 Blender add-on.
- `components-framework.md`: the rule for the second pass: components (GPU data structures, parallel gathers) and
  failure modes (fast particles crossing many cells, corner collisions, and so on).
- `components.md` / `.json`: the components and failure modes found, with their scores and built status.
- `rebuild-complexity.html`: the page that combines both passes.

## Reading it now

Since then the particles module was finished (Tasks 14 to 24, 2026-11-30), so the particles share is now fully
built. Every GPU path is compiled but has never run, so each GPU "built" still carries hardware risk.
Paths in the files are relative to the parent folder that holds both checkouts.
