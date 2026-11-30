# Components and failure modes of the FluidiTy rebuild (second pass)

The first pass (framework.md, groupA/B/C.json in this folder) scored FUNCTIONS. This pass scores what it missed:
(1) the COMPONENTS the functions are built on, and (2) the FAILURE MODES of the whole run, as their own work items.
Sources as in framework.md (designs in full where needed, plans, the built code in
../FluidiTy-rebuild/src/fluidity).

## 1. Components

List every component the rebuild needs: data structures (sparse mixed-size block grid and its tables, particle
arrays with grouping, cell_begin/group_begin indexes and the two-buffer try, buffers and run memory, mesh box tree,
pressure ladder levels, loaded batch pieces, snapshots, output queue...), parallel algorithms (stable radix order,
prefix sums, fixed-order tree sums without atomics, gathers and scatters, grouping, table builds, border searches,
label propagation, CG / multigrid sweeps, compaction and placement for split/merge), and GPU kernels with special
constraints (contact kernel register pressure, per-face owned sums). For each:
- which modules use it, built or not (check the code);
- G, GPU data-structure work 1-5: layout, indexing, low copy count, device/host split, memory budget;
- A, parallel-algorithm work 1-5: gather/scatter, prefix sums, determinism without atomics, identical bytes across
  CPU/GPU and across block cuts;
- R, reliability 1-5: how hard to make it never fail silently (bounds, overflow, aliasing, first-failure ordering);
- Perf, performance risk 1-5: must meet time/memory targets, may need redesign after measurement;
- component score = 4 x (1 + (G-1)/2) x (1 + (A-1)/2) x (1 + (R-1)/4) x (1 + (Perf-1)/4).

## 2. Failure modes as work

Catalogue the run's failure modes, cross-cutting, each as one row: e.g. a particle fast enough to cross several
cells in a step (travel limit, CFL, rejected tries), a collision in a corner or a wedge between several solids, a
particle squeezed between a moving and a fixed solid, a plate seen from the wrong side, a particle leaving through an
open side, a resize cascade or a size that cannot be met, more blocks than the limit, a block cut that changes sums,
a solve that does not converge (syrup in batches), mass loss in split/merge, a merge that adds energy, rounding near
cell sides, NaN propagation, memory exhaustion mid-run, a resumed run that differs, a library or Blender version
change. Add the ones the designs name (their open-risk and limits sections). For each: modules involved; how the
design handles it (prevented / detected and rejected / accepted limit / open); D, difficulty to handle 1-5; E, how
often it happens in real scenes 1-5; built handling yes/partly/no; failure score = 3 x D x (1 + (E-1)/2).

## Output

Write docs/superpowers/estimates/2026-11-29-functional-analysis/components.json:
{"components":[{"name":..,"modules":[..],"built":"yes|partly|no","G":..,"A":..,"R":..,"Perf":..,"score":..,"why":".."}],
 "failure_modes":[{"name":..,"modules":[..],"handling":"prevented|rejected|accepted|open","D":..,"E":..,
 "built":"yes|partly|no","score":..,"note":".."}]}
and components.md (readable, at most 200 lines). Reply with a 10-line summary (totals built / left for components and
for failure modes, the five biggest of each). Read-only on the repositories.
