// Test-only: the cases of the count rule that the thread-order test and the GPU test both run.
//
// Purpose: give the test that replays the per-item steps on the CPU and the test that runs them on the GPU one written
//   list of cases, so that both cover the same branches of the steps, and one way to commit the first state of a case.
//
// Idea: a case is the particles of each material, the extra arrays a material carries (ingredient fractions, plate
//   sides), whether the fitted velocity change flag is off, the grid, the number of passes and the room. The cases
//   are chosen so that every branch of the per-item steps runs in at least one: a cell of the smallest size level that
//   splits for two generations, chunks of eight, of two to seven and of one, a chunk whose `gap` turns the merge down,
//   particles with and without kCarriesFittedChange (the stored matrix read as zero, and its energy lost), a mixture
//   whose fractions merge, two plate sides in one cell, a particle limit that is just met, a cell whose run crosses
//   the limit of a thread block, and the cascade from fine cells to coarse ones and back.
//   Example: the case "flags off and on" holds the split parent, the eight close particles and the three
//   waiting ones with their kCarriesFittedChange flag cleared and a stored matrix that is not zero, and a second
//   material with the flag on.
//
// Owns:    CaseGrid, CountCaseMaterial, CountCase, BuildCascadeCountCase, BuildCountCases, ComputePassCount,
//          CaseGrids, BuildCaseGrids, FindGridOfPass, ApplyFirstCommit, ApplyFittedChangeOffForTest
// Uses:    CPU-only guard (base/cpu_only.h), TestParticle, BuildSixMaterials (particles/testing/particles_support.h),
//          MaterialParticlesSettings, Particles (particles/particles.h), PlateSide (contact/solid_shapes.h), TestGrid
//          (grid/testing/grid_support.h)
// Implementation uses: AddParticles (particles/add_particles.h), GroupParticlesByBlock
//          (particles/group_particles_by_block.h), BuildTry, CommitTry (particles/particles_try.h)
// Used by: tests/particles/count_rule_steps_in_every_thread_order.test.cc, tests/particles/count_rule_on_gpu.test.cc
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

// The guard comes first, so GPU code that includes this file stops at the guard before any library header.
#include "fluidity/base/cpu_only.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <string>
#include <vector>

#include "fluidity/base/run_on.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/particles/particles.h"
#include "fluidity/particles/particles_error.h"
#include "fluidity/particles/testing/particles_support.h"

namespace fluidity::particles {

// The grid a case runs on.
enum class CaseGrid : std::uint8_t {
  kBigCells,  // BuildBigCellsGrid: every cell of size level 0.
  kCascade,  // BuildCascadeGrid: step 0 for the first commit, a step of its own for each pass.
};

// The particles of one material of a case and the arrays they carry beyond the common ones.
struct CountCaseMaterial {
  MaterialParticlesSettings settings{};
  std::vector<TestParticle> particles;
  // ingredient_count entries for each particle, in particle order; empty for a material of one ingredient.
  std::vector<double> ingredient_fractions;
  std::vector<contact::PlateSide> plate_side;  // One for each particle; empty for a material that carries none.
  // The kCarriesFittedChange flag of every particle is cleared after the first commit, so the particles keep the
  // matrix they were added with and the count rule must read it as zero.
  bool is_fitted_change_off = false;
};

// One case: the materials in material order, the grid and the passes.
struct CountCase {
  std::string name;
  std::vector<CountCaseMaterial> materials;
  CaseGrid grid = CaseGrid::kCascade;
  // kCascade only: the step (0 to 2) of the grid of each pass after the first commit, which is on step 0. Empty: the
  // case runs pass_count passes on step 0.
  std::vector<int> cascade_step_of_pass;
  int pass_count = 1;
  std::size_t max_added_per_try = 512;
};

// The cascade case: the surface-split parent (id 1), the three waiting (ids 2 to 4) and the eight close (ids 5 to 12)
// of the cascade grid, in one liquid, or in a liquid and the gas markers with the same particles. 17 passes: the parent
// splits into 64 and the eight merge in pass 1, the three merge in pass 16.
CountCase BuildCascadeCountCase(std::size_t material_count);

// Every case the tests run, in a fixed order: the cascade with one and with two materials, a crowd that crosses a
// thread block, a drawn cloud with snow, flags off, a chunk the `gap` turns down, a mixture, two plate sides, a
// particle limit that is just met, and the three-level cascade.
std::vector<CountCase> BuildCountCases();

// The number of passes a case runs.
int ComputePassCount(const CountCase& count_case);

// The grids of a case on one processor: the one grid of kBigCells, or the grids of cascade steps 0 to the largest step
// the case uses, in step order.
struct CaseGrids {
  std::vector<grid::TestGrid> grids;
};

// Builds the grids of `count_case` on `run_on`, version step + 1 for step `step`.
// Fails: the GridFailure of the first grid that does not build.
std::expected<CaseGrids, grid::GridFailure> BuildCaseGrids(const CountCase& count_case, RunOn run_on);

// The grid of pass `pass` (1 for the first pass).
const grid::StaggeredGrid& FindGridOfPass(const CaseGrids& case_grids, const CountCase& count_case, int pass);

// Adds the particles of every material of the case to a try, groups them on `grid` and commits at time 0.5; then clears
// kCarriesFittedChange on the particles of the materials that ask for it.
// Fails: the failure of the first call that fails.
std::expected<void, ParticlesFailure>
ApplyFirstCommit(Particles& particles, const grid::StaggeredGrid& grid, const CountCase& count_case);

// Clears kCarriesFittedChange in the committed flags of every particle of material `material_index`, whichever
// processor they are on. The stored matrices stay.
// Fails: kBadInput for a material index that does not exist; kRunOnCallFailed or kOutOfMemory from the copies.
std::expected<void, ParticlesFailure> ApplyFittedChangeOffForTest(Particles& particles, std::size_t material_index);

}  // namespace fluidity::particles
