// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// Builds the pressure ladder and applies one pass down and up it on the GPU (BuildPressureLadder and
// ApplyPressureLadder on equations and buffers that live on the GPU) for the case of the ladder with two size levels (4
// x 4 x 4 cells of liquid: one blob of 64 equations that a direct solve ends after one merge), the mixed-size scene (a
// sealed blob and an open blob of 76 cells each, two sizes of cell) and the mixed-size scene with a scale on every face
// place, and compares each with the CPU's on the same scene. The scenes are built on the CPU and copied to a GPU grid
// (pressure/testing/gpu_equation_mirror.h); the equations and the ladder are built on each processor. The GPU runs the
// same steps as the CPU with contraction off, each cell gathers the connections at it in the order of the CPU's sums,
// the grouping, the sorts and the prefix sums are base's, and every blob builds its own factor, so the two are the same
// bytes unless a value is NaN: nothing here calls a function but the square root of the Cholesky factor, which IEEE 754
// rounds exactly, so every comparison is bit for bit: the rung table, every array of the ladder over the range the
// rungs use, the factors, and the result of the pass at every cell place. A scene whose pass gives 0 everywhere would
// match a GPU half that writes nothing, so every scene must give a result that is not 0. The results of every GPU run
// go to WriteResultDigest, so a repeat run shows that the GPU wrote the same bytes twice. A volume error that is not
// finite must give the CPU's failure, and an array on the CPU beside buffers on the GPU is kRunOnCallFailed.
//
// The pass of a solve's iteration (ApplyPressureLadderInSolve) makes no read of the GPU and works on the solve's
// progress record: on a running record it gives the result of the pass on its own to the bit; on a record that shows
// the solve ended it writes nothing; a failure of its first stage ends the record with the failure key under pass
// kPassLadder, and the pass launched again with the key (ApplyPressureLadderOnFailureKey) writes the CPU's failure.

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/run_on_call.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/grid/staggered_grid.h"
#include "fluidity/grid/testing/grid_support.h"
#include "fluidity/pressure/geometry_types.h"
#include "fluidity/pressure/pressure_buffers.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_error.h"
#include "fluidity/pressure/pressure_ladder.h"
#include "fluidity/pressure/pressure_ladder_gpu.h"
#include "fluidity/pressure/pressure_ladder_steps.h"
#include "fluidity/pressure/pressure_solve_steps.h"
#include "fluidity/pressure/pressure_status_record.h"
#include "fluidity/pressure/testing/gpu_equation_mirror.h"
#include "fluidity/pressure/testing/held_values.h"
#include "fluidity/pressure/testing/ladder_scenes.h"
#include "fluidity/pressure/testing/pressure_scenes.h"

namespace fluidity::pressure {
namespace {

// clang-tidy: a test expands one branch for each EXPECT_ macro, so a loop of checks counts as complex.
// NOLINTBEGIN(readability-function-cognitive-complexity)

// One scene on both processors: the CPU scene and its buffers, the mirror on the GPU, and the equations built on each.
struct Case {
  std::string name;
  std::unique_ptr<grid::TestGrid> cpu_grid;
  std::unique_ptr<LadderScene> cpu_scene;
  std::unique_ptr<GpuEquationMirror> mirror;
  PressureEquations cpu_equations;
  PressureEquations gpu_equations;
  std::vector<double> scale;  // No unit, one for each face place; empty for no scale.
  std::vector<double> volume_error;  // m3/s, one for each cell place.
};

std::size_t ComputeCellPlaceCount(const grid::StaggeredGrid& staggered_grid) {
  return std::size_t{staggered_grid.counts().cell_blocks} * grid::kCellPlacesPerBlock;
}

std::size_t ComputeFacePlaceCount(const grid::StaggeredGrid& staggered_grid) {
  return std::size_t{staggered_grid.counts().cell_blocks} * grid::kFacePlacesPerBlock;
}

// Closes the pieces between the cells whose centres are below `plane` and the cells above it, on the x axis.
void ApplyClosedPiecesAcrossPlane(const grid::StaggeredGrid& staggered_grid, double plane, LadderScene& scene) {
  const grid::GridTables tables = staggered_grid.tables(RunOn::kCpu);
  for (std::uint32_t place = 0; place < staggered_grid.counts().cell_blocks * 240U; ++place) {
    if (tables.face_piece_kinds[place] != grid::FacePieceKind::kBetweenCells) {
      continue;
    }
    const grid::FacePlaceIndex face{place};
    const Vec3 low_centre = grid::ComputeCellCenter(tables, grid::FindCellLow(tables, face));
    const Vec3 high_centre = grid::ComputeCellCenter(tables, grid::FindCellHigh(tables, face));
    if (low_centre.x < plane && high_centre.x > plane) {
      scene.snapshot.stored->face_pieces.data()[place] = FacePieceGeometry{};
    }
  }
}

// Builds the case: the CPU scene by `rule` (the pieces across x = 0.3 m closed when `close_plane` is set), the mirror
// on the GPU grid, the buffers of the GPU sized for the ladder, the equations on both, and the patterns. False, with a
// failed expectation, when a build failed.
bool BuildCase(
    const std::string& name,
    std::expected<grid::TestGrid, grid::GridFailure> cpu_grid,
    std::expected<grid::TestGrid, grid::GridFailure> gpu_grid,
    const LiquidRule& rule,
    bool close_plane,
    bool is_scaled,
    Case& scene_case,
    std::uint32_t direct_solve_room = 0
) {
  EXPECT_TRUE(cpu_grid.has_value() && gpu_grid.has_value()) << name;
  if (!cpu_grid.has_value() || !gpu_grid.has_value()) {
    return false;
  }
  scene_case.name = name;
  scene_case.cpu_grid = std::make_unique<grid::TestGrid>(std::move(*cpu_grid));
  const grid::StaggeredGrid& staggered_grid = scene_case.cpu_grid->grid;
  const BufferSizes sizes = BuildLadderBufferSizes(staggered_grid.counts().cell_blocks, direct_solve_room);
  scene_case.cpu_scene = BuildLadderScene(staggered_grid, sizes, rule);
  EXPECT_NE(scene_case.cpu_scene, nullptr) << name;
  if (scene_case.cpu_scene == nullptr) {
    return false;
  }
  if (close_plane) {
    ApplyClosedPiecesAcrossPlane(staggered_grid, 0.3, *scene_case.cpu_scene);
  }
  scene_case.mirror = BuildGpuEquationMirror(std::move(*gpu_grid), scene_case.cpu_scene->inputs());
  EXPECT_NE(scene_case.mirror, nullptr) << name;
  if (scene_case.mirror == nullptr) {
    return false;
  }
  // The mirror's own buffers are sized for one size level; the ladder needs the room of a grid of several.
  std::expected<PressureBuffersHeld, PressureFailure> held = BuildHeldPressureBuffers(sizes, RunOn::kGpu);
  EXPECT_TRUE(held.has_value()) << name;
  if (!held.has_value()) {
    return false;
  }
  scene_case.mirror->held = std::move(*held);
  const auto cpu = BuildPressureEquations(scene_case.cpu_scene->inputs(), *scene_case.cpu_scene->held.buffers);
  const auto gpu = BuildPressureEquations(scene_case.mirror->inputs, *scene_case.mirror->held.buffers);
  EXPECT_TRUE(cpu.has_value() && gpu.has_value()) << name;
  if (!cpu.has_value() || !gpu.has_value()) {
    return false;
  }
  scene_case.cpu_equations = *cpu;
  scene_case.gpu_equations = *gpu;
  if (is_scaled) {
    for (std::size_t place = 0; place < ComputeFacePlaceCount(staggered_grid); ++place) {
      scene_case.scale.push_back(0.25 + (0.75 * static_cast<double>(place % 4) / 3.0));
    }
  }
  for (std::size_t place = 0; place < ComputeCellPlaceCount(staggered_grid); ++place) {
    scene_case.volume_error.push_back(1e-6 * std::sin(static_cast<double>(place) + 1.0));
  }
  return true;
}

// The cases: the case of two size levels, the mixed-size scene, and the mixed-size scene with a scale.
std::vector<std::unique_ptr<Case>> BuildCases() {
  std::vector<std::unique_ptr<Case>> cases;
  const auto is_all_liquid = [](grid::CellId /*cell*/, Vec3 /*centre*/) {
    return true;
  };
  auto two_size_levels = std::make_unique<Case>();
  EXPECT_TRUE(BuildCase(
      "two size levels",
      BuildBoxGrid(RunOn::kCpu, {}, 0.1, {.x = 4, .y = 4, .z = 4}),
      BuildBoxGrid(RunOn::kGpu, {}, 0.1, {.x = 4, .y = 4, .z = 4}),
      is_all_liquid,
      false,
      true,
      *two_size_levels
  ));
  cases.push_back(std::move(two_size_levels));
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0.2, .y = 0.1, .z = 0.1},
      .high_corner = {.x = 0.6, .y = 0.3, .z = 0.3},
  };
  const auto is_in_a_blob = [](grid::CellId /*cell*/, Vec3 centre) {
    return centre.x < 0.3 || centre.x > 0.5;
  };
  for (const bool is_scaled : {false, true}) {
    auto mixed = std::make_unique<Case>();
    EXPECT_TRUE(BuildCase(
        is_scaled ? "mixed-size, scaled" : "mixed-size",
        BuildTwoLevelGrid(RunOn::kCpu, {}, 0.05, {.x = 8, .y = 4, .z = 4}, split_box),
        BuildTwoLevelGrid(RunOn::kGpu, {}, 0.05, {.x = 8, .y = 4, .z = 4}, split_box),
        is_in_a_blob,
        true,
        is_scaled,
        *mixed
    ));
    cases.push_back(std::move(mixed));
  }
  return cases;
}

// The mixed-size scene (a sealed blob and an open blob of 76 cells each, two sizes of cell) with `direct_solve_room`
// doubles of direct-solve room (0: the default of 32 per cell place). False, with a failed expectation, when a build
// failed.
bool BuildMixedSizeCase(bool is_scaled, std::uint32_t direct_solve_room, Case& scene_case) {
  const contact::DomainBox split_box = {
      .low_corner = {.x = 0.2, .y = 0.1, .z = 0.1},
      .high_corner = {.x = 0.6, .y = 0.3, .z = 0.3},
  };
  const auto is_in_a_blob = [](grid::CellId /*cell*/, Vec3 centre) {
    return centre.x < 0.3 || centre.x > 0.5;
  };
  return BuildCase(
      is_scaled ? "mixed-size, scaled" : "mixed-size",
      BuildTwoLevelGrid(RunOn::kCpu, {}, 0.05, {.x = 8, .y = 4, .z = 4}, split_box),
      BuildTwoLevelGrid(RunOn::kGpu, {}, 0.05, {.x = 8, .y = 4, .z = 4}, split_box),
      is_in_a_blob,
      true,
      is_scaled,
      scene_case,
      direct_solve_room
  );
}

// Reads the whole of a buffer on either processor to the CPU.
template <typename Value>
std::vector<Value> ReadWhole(const Buffer<Value>& buffer) {
  std::vector<Value> on_cpu(buffer.size());
  EXPECT_TRUE(ReadBuffer<Value>(buffer, std::span<Value>(on_cpu)).has_value());
  return on_cpu;
}

// Builds the ladder on the CPU or the GPU side of the case and applies one pass; returns the rung count, or -1 when a
// call failed (a failed expectation is recorded). `result` is the pass's result, one value for each cell place, and
// `side_arrays` the arrays of the side's buffers.
struct SideResult {
  int rung_count = -1;
  std::vector<double> result;
};

SideResult BuildSideResult(Case& scene_case, bool is_gpu) {
  SideResult side;
  const grid::StaggeredGrid& staggered_grid = is_gpu ? scene_case.mirror->test_grid.grid : scene_case.cpu_grid->grid;
  PressureBuffers& buffers = is_gpu ? *scene_case.mirror->held.buffers : *scene_case.cpu_scene->held.buffers;
  const PressureEquations& equations = is_gpu ? scene_case.gpu_equations : scene_case.cpu_equations;
  std::optional<grid::FaceValues<double>> gpu_scale;
  std::optional<HeldFaceValues<double>> cpu_scale;
  const grid::FaceValues<double>* scale = nullptr;
  if (!scene_case.scale.empty()) {
    if (is_gpu) {
      gpu_scale = BuildGpuFaceValues<double>(*scene_case.mirror, scene_case.scale);
      EXPECT_TRUE(gpu_scale.has_value());
      scale = gpu_scale.has_value() ? &*gpu_scale : nullptr;
    } else {
      cpu_scale = BuildHeldFaceValues<double>(staggered_grid, 1.0);
      EXPECT_TRUE(cpu_scale.has_value());
      if (cpu_scale.has_value()) {
        for (std::size_t place = 0; place < scene_case.scale.size(); ++place) {
          cpu_scale->values.data()[place] = scene_case.scale[place];
        }
        scale = &cpu_scale->values;
      }
    }
    if (scale == nullptr) {
      return side;
    }
  }
  const std::expected<int, PressureFailure> rung_count = BuildPressureLadder(equations, scale, buffers);
  EXPECT_TRUE(rung_count.has_value()) << scene_case.name;
  if (!rung_count.has_value()) {
    return side;
  }
  side.rung_count = *rung_count;
  std::optional<HeldCellValues<double>> cpu_input;
  std::optional<HeldCellValues<double>> cpu_output;
  std::optional<grid::CellValues<double>> gpu_input;
  std::optional<grid::CellValues<double>> gpu_output;
  const std::vector<double> zeros(scene_case.volume_error.size(), 7777.0);
  const grid::CellValues<double>* input = nullptr;
  grid::CellValues<double>* output = nullptr;
  if (is_gpu) {
    gpu_input = BuildGpuCellValues<double>(*scene_case.mirror, scene_case.volume_error);
    gpu_output = BuildGpuCellValues<double>(*scene_case.mirror, zeros);
    EXPECT_TRUE(gpu_input.has_value() && gpu_output.has_value());
    if (!gpu_input.has_value() || !gpu_output.has_value()) {
      return side;
    }
    input = &*gpu_input;
    output = &*gpu_output;
  } else {
    cpu_input = BuildHeldCellValues<double>(staggered_grid, 0.0);
    cpu_output = BuildHeldCellValues<double>(staggered_grid, 7777.0);
    EXPECT_TRUE(cpu_input.has_value() && cpu_output.has_value());
    if (!cpu_input.has_value() || !cpu_output.has_value()) {
      return side;
    }
    for (std::size_t place = 0; place < scene_case.volume_error.size(); ++place) {
      cpu_input->values.data()[place] = scene_case.volume_error[place];
    }
    input = &cpu_input->values;
    output = &cpu_output->values;
  }
  const std::expected<void, PressureFailure> applied = ApplyPressureLadder(equations, *input, *output, buffers);
  EXPECT_TRUE(applied.has_value()) << scene_case.name;
  if (!applied.has_value()) {
    return side;
  }
  if (is_gpu) {
    side.result = ReadWhole(output->buffer());
  } else {
    side.result.resize(scene_case.volume_error.size());
    for (std::size_t place = 0; place < side.result.size(); ++place) {
      side.result[place] = output->data()[place];
    }
  }
  return side;
}

// Compares the bits of two ranges of doubles.
void CheckSameDoubles(
    const std::vector<double>& cpu,
    const std::vector<double>& gpu,
    std::size_t count,
    const std::string& what
) {
  ASSERT_GE(cpu.size(), count) << what;
  ASSERT_GE(gpu.size(), count) << what;
  for (std::size_t place = 0; place < count; ++place) {
    ASSERT_EQ(std::bit_cast<std::uint64_t>(cpu[place]), std::bit_cast<std::uint64_t>(gpu[place]))
        << what << " at " << place;
  }
}

// Compares the arrays of the ladder of two sides over the ranges their rungs use.
void CheckSameLadder(const PressureArrays& cpu, const PressureArrays& gpu, const std::string& name) {
  const BuiltLadder& cpu_ladder = cpu.built_ladder;
  const BuiltLadder& gpu_ladder = gpu.built_ladder;
  ASSERT_EQ(cpu_ladder.rung_count, gpu_ladder.rung_count) << name;
  EXPECT_EQ(cpu_ladder.blobs_without_direct_solve, gpu_ladder.blobs_without_direct_solve) << name;
  EXPECT_EQ(cpu_ladder.direct_solve_values_used, gpu_ladder.direct_solve_values_used) << name;
  EXPECT_EQ(cpu_ladder.blob_count, gpu_ladder.blob_count) << name;
  const std::vector<double> cpu_own = ReadWhole(cpu.ladder_own_weights);
  const std::vector<double> gpu_own = ReadWhole(gpu.ladder_own_weights);
  const std::vector<double> cpu_weights = ReadWhole(cpu.ladder_connection_weights);
  const std::vector<double> gpu_weights = ReadWhole(gpu.ladder_connection_weights);
  const std::vector<std::uint64_t> cpu_ends = ReadWhole(cpu.ladder_connection_ends);
  const std::vector<std::uint64_t> gpu_ends = ReadWhole(gpu.ladder_connection_ends);
  const std::vector<std::uint32_t> cpu_members = ReadWhole(cpu.ladder_member_lists);
  const std::vector<std::uint32_t> gpu_members = ReadWhole(gpu.ladder_member_lists);
  const std::vector<std::uint32_t> cpu_coarse = ReadWhole(cpu.ladder_coarse_cell_of_cell);
  const std::vector<std::uint32_t> gpu_coarse = ReadWhole(gpu.ladder_coarse_cell_of_cell);
  for (std::uint32_t rung = 0; rung < cpu_ladder.rung_count; ++rung) {
    const LadderRung& cpu_rung = cpu_ladder.rungs[rung];
    const LadderRung& gpu_rung = gpu_ladder.rungs[rung];
    EXPECT_EQ(cpu_rung.first_cell, gpu_rung.first_cell) << name << " rung " << rung;
    EXPECT_EQ(cpu_rung.cell_count, gpu_rung.cell_count) << name << " rung " << rung;
    EXPECT_EQ(cpu_rung.first_connection, gpu_rung.first_connection) << name << " rung " << rung;
    EXPECT_EQ(cpu_rung.connection_count, gpu_rung.connection_count) << name << " rung " << rung;
    EXPECT_EQ(cpu_rung.first_member, gpu_rung.first_member) << name << " rung " << rung;
    EXPECT_EQ(cpu_rung.lower_cell_count, gpu_rung.lower_cell_count) << name << " rung " << rung;
    EXPECT_EQ(cpu_rung.member_count, gpu_rung.member_count) << name << " rung " << rung;
    if (rung == 0) {
      continue;
    }
    for (std::uint32_t cell = 0; cell < cpu_rung.cell_count; ++cell) {
      ASSERT_EQ(
          std::bit_cast<std::uint64_t>(cpu_own[cpu_rung.first_cell + cell]),
          std::bit_cast<std::uint64_t>(gpu_own[cpu_rung.first_cell + cell])
      ) << name
        << " own weight, rung " << rung << " cell " << cell;
    }
    for (std::uint32_t connection = 0; connection < cpu_rung.connection_count; ++connection) {
      const std::size_t place = std::size_t{cpu_rung.first_connection} + connection;
      ASSERT_EQ(cpu_ends[place], gpu_ends[place]) << name << " ends, rung " << rung << " connection " << connection;
      ASSERT_EQ(std::bit_cast<std::uint64_t>(cpu_weights[place]), std::bit_cast<std::uint64_t>(gpu_weights[place]))
          << name << " weight, rung " << rung << " connection " << connection;
    }
    for (std::uint32_t member = 0; member < cpu_rung.member_count; ++member) {
      ASSERT_EQ(
          cpu_members[std::size_t{cpu_rung.first_member} + member],
          gpu_members[std::size_t{cpu_rung.first_member} + member]
      ) << name
        << " member, rung " << rung << " entry " << member;
    }
    for (std::uint32_t lower = 0; lower < cpu_rung.lower_cell_count; ++lower) {
      ASSERT_EQ(
          cpu_coarse[std::size_t{cpu_rung.first_member} + lower],
          gpu_coarse[std::size_t{cpu_rung.first_member} + lower]
      ) << name
        << " coarse cell, rung " << rung << " cell " << lower;
    }
  }
  const std::vector<LadderBlobEnd> cpu_blob_ends = ReadWhole(cpu.ladder_blob_ends);
  const std::vector<LadderBlobEnd> gpu_blob_ends = ReadWhole(gpu.ladder_blob_ends);
  const std::vector<std::uint32_t> cpu_terminal = ReadWhole(cpu.ladder_terminal_cells);
  const std::vector<std::uint32_t> gpu_terminal = ReadWhole(gpu.ladder_terminal_cells);
  for (std::uint32_t blob = 0; blob < cpu_ladder.blob_count; ++blob) {
    EXPECT_EQ(cpu_blob_ends[blob].terminal_rung, gpu_blob_ends[blob].terminal_rung) << name << " blob " << blob;
    EXPECT_EQ(cpu_blob_ends[blob].first_terminal_cell, gpu_blob_ends[blob].first_terminal_cell)
        << name << " blob " << blob;
    EXPECT_EQ(cpu_blob_ends[blob].cell_count, gpu_blob_ends[blob].cell_count) << name << " blob " << blob;
    EXPECT_EQ(cpu_blob_ends[blob].factor_offset, gpu_blob_ends[blob].factor_offset) << name << " blob " << blob;
    for (std::uint32_t entry = 0; entry < cpu_blob_ends[blob].cell_count; ++entry) {
      EXPECT_EQ(
          cpu_terminal[cpu_blob_ends[blob].first_terminal_cell + entry],
          gpu_terminal[cpu_blob_ends[blob].first_terminal_cell + entry]
      ) << name
        << " terminal cell, blob " << blob << " entry " << entry;
    }
  }
  CheckSameDoubles(
      ReadWhole(cpu.direct_solve_factors),
      ReadWhole(gpu.direct_solve_factors),
      cpu_ladder.direct_solve_values_used,
      name + " factor"
  );
}

std::vector<std::uint64_t> ToDigestWords(const std::vector<double>& values) {
  std::vector<std::uint64_t> words;
  words.reserve(values.size());
  for (const double value : values) {
    words.push_back(std::bit_cast<std::uint64_t>(value));
  }
  return words;
}

TEST(PressureLadder, OnGpu_MatchesCpu) {
  const std::vector<std::unique_ptr<Case>> cases = BuildCases();
  ASSERT_EQ(cases.size(), 3U);
  for (const std::unique_ptr<Case>& scene_case : cases) {
    const SideResult cpu = BuildSideResult(*scene_case, false);
    const SideResult gpu = BuildSideResult(*scene_case, true);
    ASSERT_GE(cpu.rung_count, 2) << scene_case->name;
    ASSERT_EQ(cpu.rung_count, gpu.rung_count) << scene_case->name;
    CheckSameLadder(
        ToPressureArrays(*scene_case->cpu_scene->held.buffers),
        ToPressureArrays(*scene_case->mirror->held.buffers),
        scene_case->name
    );
    ASSERT_EQ(cpu.result.size(), gpu.result.size()) << scene_case->name;
    CheckSameDoubles(cpu.result, gpu.result, cpu.result.size(), scene_case->name + " pass result");
    bool is_any_non_zero = false;
    for (const double value : gpu.result) {
      is_any_non_zero = is_any_non_zero || (value != 0.0 && value != 7777.0);
    }
    EXPECT_TRUE(is_any_non_zero) << scene_case->name;
    const std::vector<std::uint64_t> words = ToDigestWords(gpu.result);
    WriteResultDigest("The pressure ladder on the GPU, " + scene_case->name, std::span<const std::uint64_t>(words));
  }
}

TEST(PressureLadder, OnGpuTwice_SameFields) {
  const std::vector<std::unique_ptr<Case>> cases = BuildCases();
  ASSERT_FALSE(cases.empty());
  for (const std::unique_ptr<Case>& scene_case : cases) {
    const SideResult first = BuildSideResult(*scene_case, true);
    const SideResult second = BuildSideResult(*scene_case, true);
    EXPECT_EQ(ToDigestWords(first.result), ToDigestWords(second.result)) << scene_case->name;
    EXPECT_EQ(first.rung_count, second.rung_count) << scene_case->name;
  }
}

TEST(PressureLadder, VolumeErrorNotFinite_OnGpuReportsTheCpuFailure) {
  std::vector<std::unique_ptr<Case>> cases = BuildCases();
  ASSERT_EQ(cases.size(), 3U);
  Case& scene_case = *cases[1];
  const SideResult cpu_ladder = BuildSideResult(scene_case, false);
  const SideResult gpu_ladder = BuildSideResult(scene_case, true);
  ASSERT_GE(cpu_ladder.rung_count, 2);
  ASSERT_EQ(cpu_ladder.rung_count, gpu_ladder.rung_count);
  const EquationArrays& cpu_record = *scene_case.cpu_equations.arrays;
  const std::uint32_t first_place = cpu_record.cell_equations[3].cell_index.value;
  const std::uint32_t second_place = cpu_record.cell_equations[90].cell_index.value;
  std::vector<double> bad = scene_case.volume_error;
  bad[first_place] = std::numeric_limits<double>::quiet_NaN();
  bad[second_place] = std::numeric_limits<double>::infinity();
  auto cpu_input = BuildHeldCellValues<double>(scene_case.cpu_grid->grid, 0.0);
  auto cpu_output = BuildHeldCellValues<double>(scene_case.cpu_grid->grid, 0.0);
  ASSERT_TRUE(cpu_input.has_value() && cpu_output.has_value());
  for (std::size_t place = 0; place < bad.size(); ++place) {
    cpu_input->values.data()[place] = bad[place];
  }
  const auto cpu = ApplyPressureLadder(
      scene_case.cpu_equations,
      cpu_input->values,
      cpu_output->values,
      *scene_case.cpu_scene->held.buffers
  );
  ASSERT_FALSE(cpu.has_value());
  auto gpu_input = BuildGpuCellValues<double>(*scene_case.mirror, bad);
  auto gpu_output = BuildGpuCellValues<double>(*scene_case.mirror, std::vector<double>(bad.size(), 0.0));
  ASSERT_TRUE(gpu_input.has_value() && gpu_output.has_value());
  const auto gpu =
      ApplyPressureLadder(scene_case.gpu_equations, *gpu_input, *gpu_output, *scene_case.mirror->held.buffers);
  ASSERT_FALSE(gpu.has_value());
  EXPECT_EQ(gpu.error().error, cpu.error().error);
  EXPECT_EQ(gpu.error().cell_index.value, cpu.error().cell_index.value);
  EXPECT_EQ(gpu.error().cell_index.value, first_place);
}

// The solve's progress record on the GPU, started as a running solve or as one in `end`, for the tests of the pass
// inside a solve.
std::optional<Buffer<ProgressRecord>> BuildProgressOnGpu(SolveEnd end) {
  std::expected<Buffer<ProgressRecord>, BufferError> built = BuildBuffer<ProgressRecord>(RunOn::kGpu, 1);
  EXPECT_TRUE(built.has_value());
  if (!built.has_value()) {
    return std::nullopt;
  }
  ProgressRecord record;
  record.iteration = 5;
  record.end = end;
  EXPECT_TRUE(WriteBuffer<ProgressRecord>(std::span<const ProgressRecord>(&record, 1), *built).has_value());
  return std::move(*built);
}

ProgressRecord ReadProgressOnGpu(const Buffer<ProgressRecord>& progress) {
  ProgressRecord record;
  EXPECT_TRUE(ReadBuffer<ProgressRecord>(progress, std::span<ProgressRecord>(&record, 1)).has_value());
  return record;
}

TEST(PressureLadder, InSolveOnARunningRecord_GivesThePassOnItsOwnToTheBit) {
  std::vector<std::unique_ptr<Case>> cases = BuildCases();
  ASSERT_EQ(cases.size(), 3U);
  Case& scene_case = *cases[1];
  ASSERT_TRUE(scene_case.scale.empty());
  const SideResult on_its_own = BuildSideResult(scene_case, true);
  ASSERT_GE(on_its_own.rung_count, 2);
  PressureBuffers& buffers = *scene_case.mirror->held.buffers;
  ASSERT_TRUE(BuildBlobListsOfLadderPasses(scene_case.gpu_equations, buffers).has_value());
  std::optional<Buffer<ProgressRecord>> progress = BuildProgressOnGpu(SolveEnd::kRunning);
  ASSERT_TRUE(progress.has_value());
  auto input = BuildGpuCellValues<double>(*scene_case.mirror, scene_case.volume_error);
  auto output =
      BuildGpuCellValues<double>(*scene_case.mirror, std::vector<double>(scene_case.volume_error.size(), 7777.0));
  ASSERT_TRUE(input.has_value() && output.has_value());
  ASSERT_TRUE(
      ApplyPressureLadderInSolve(scene_case.gpu_equations, input->data(), output->data(), progress->data(), buffers)
          .has_value()
  );
  CheckSameDoubles(on_its_own.result, ReadWhole(output->buffer()), on_its_own.result.size(), "pressure change");
  const ProgressRecord record = ReadProgressOnGpu(*progress);
  EXPECT_EQ(record.end, SolveEnd::kRunning);
  EXPECT_EQ(record.failure_key, kNoFailureKey);
  EXPECT_EQ(record.iteration, 5U);
}

TEST(PressureLadder, InSolveOnAnEndedRecord_WritesNothing) {
  std::vector<std::unique_ptr<Case>> cases = BuildCases();
  Case& scene_case = *cases[1];
  const SideResult on_its_own = BuildSideResult(scene_case, true);
  ASSERT_GE(on_its_own.rung_count, 2);
  PressureBuffers& buffers = *scene_case.mirror->held.buffers;
  ASSERT_TRUE(BuildBlobListsOfLadderPasses(scene_case.gpu_equations, buffers).has_value());
  for (const SolveEnd end : {SolveEnd::kWithinLimits, SolveEnd::kIterationLimit, SolveEnd::kFailed}) {
    std::optional<Buffer<ProgressRecord>> progress = BuildProgressOnGpu(end);
    ASSERT_TRUE(progress.has_value());
    // A volume error that is not finite would be a failure of the first stage, if the stage ran.
    std::vector<double> bad = scene_case.volume_error;
    bad[scene_case.cpu_equations.arrays->cell_equations[3].cell_index.value] = std::numeric_limits<double>::quiet_NaN();
    auto input = BuildGpuCellValues<double>(*scene_case.mirror, bad);
    const std::vector<double> sentinels(bad.size(), 7777.0);
    auto output = BuildGpuCellValues<double>(*scene_case.mirror, sentinels);
    ASSERT_TRUE(input.has_value() && output.has_value());
    ASSERT_TRUE(
        ApplyPressureLadderInSolve(scene_case.gpu_equations, input->data(), output->data(), progress->data(), buffers)
            .has_value()
    );
    CheckSameDoubles(sentinels, ReadWhole(output->buffer()), sentinels.size(), "pressure change after the end");
    const ProgressRecord record = ReadProgressOnGpu(*progress);
    EXPECT_EQ(record.end, end);
    EXPECT_EQ(record.failure_key, kNoFailureKey);
  }
}

TEST(PressureLadder, InSolveFailure_IsSettledIntoTheRecordAndWrittenWithTheKey) {
  std::vector<std::unique_ptr<Case>> cases = BuildCases();
  Case& scene_case = *cases[1];
  const SideResult on_its_own = BuildSideResult(scene_case, true);
  ASSERT_GE(on_its_own.rung_count, 2);
  PressureBuffers& buffers = *scene_case.mirror->held.buffers;
  ASSERT_TRUE(BuildBlobListsOfLadderPasses(scene_case.gpu_equations, buffers).has_value());
  const EquationArrays& cpu_record = *scene_case.cpu_equations.arrays;
  const std::uint32_t first_place = cpu_record.cell_equations[3].cell_index.value;
  const std::uint32_t second_place = cpu_record.cell_equations[90].cell_index.value;
  std::vector<double> bad = scene_case.volume_error;
  bad[first_place] = std::numeric_limits<double>::quiet_NaN();
  bad[second_place] = std::numeric_limits<double>::infinity();
  std::optional<Buffer<ProgressRecord>> progress = BuildProgressOnGpu(SolveEnd::kRunning);
  ASSERT_TRUE(progress.has_value());
  auto input = BuildGpuCellValues<double>(*scene_case.mirror, bad);
  auto output = BuildGpuCellValues<double>(*scene_case.mirror, std::vector<double>(bad.size(), 7777.0));
  ASSERT_TRUE(input.has_value() && output.has_value());
  // The pass makes no read and reports no failure: the record holds it.
  ASSERT_TRUE(
      ApplyPressureLadderInSolve(scene_case.gpu_equations, input->data(), output->data(), progress->data(), buffers)
          .has_value()
  );
  const ProgressRecord settled = ReadProgressOnGpu(*progress);
  ASSERT_EQ(settled.end, SolveEnd::kFailed);
  EXPECT_EQ(settled.failure_key, ToSettledLadderFailureKey(ToLadderInputFailureKey(first_place)));
  // The pass again with the key: the item of the smallest key writes the failure of the CPU.
  ASSERT_TRUE(ApplyPressureLadderOnFailureKey(
                  scene_case.gpu_equations,
                  input->data(),
                  output->data(),
                  progress->data(),
                  ToLadderFailureKeyOfSettled(settled.failure_key),
                  buffers
  )
                  .has_value());
  const ProgressRecord written = ReadProgressOnGpu(*progress);
  auto cpu_input = BuildHeldCellValues<double>(scene_case.cpu_grid->grid, 0.0);
  auto cpu_output = BuildHeldCellValues<double>(scene_case.cpu_grid->grid, 0.0);
  ASSERT_TRUE(cpu_input.has_value() && cpu_output.has_value());
  for (std::size_t place = 0; place < bad.size(); ++place) {
    cpu_input->values.data()[place] = bad[place];
  }
  ASSERT_TRUE(BuildPressureLadder(scene_case.cpu_equations, nullptr, *scene_case.cpu_scene->held.buffers).has_value());
  const auto cpu = ApplyPressureLadder(
      scene_case.cpu_equations,
      cpu_input->values,
      cpu_output->values,
      *scene_case.cpu_scene->held.buffers
  );
  ASSERT_FALSE(cpu.has_value());
  EXPECT_EQ(written.failure.error, cpu.error().error);
  EXPECT_EQ(written.failure.cell_index.value, cpu.error().cell_index.value);
  EXPECT_EQ(written.failure.cell_index.value, first_place);
}

// Sets the squeeze allowance of the last equation of each blob to infinity, in the equations of `arrays` on either
// processor. False, with a failed expectation, when a copy failed.
bool ApplyInfiniteSqueezeToLastEquationOfEachBlob(PressureArrays& arrays, const PressureEquations& equations) {
  std::vector<CellEquation> cell_equations = ReadWhole(arrays.cell_equations);
  std::vector<bool> is_poisoned(equations.blobs.size(), false);
  for (std::uint32_t equation = equations.equation_count; equation > 0; --equation) {
    const std::uint32_t blob = cell_equations[equation - 1].blob_index;
    if (!is_poisoned[blob]) {
      is_poisoned[blob] = true;
      cell_equations[equation - 1].squeeze_allowance = std::numeric_limits<double>::infinity();
    }
  }
  const std::expected<void, BufferError> written =
      WriteBuffer<CellEquation>(std::span<const CellEquation>(cell_equations), arrays.cell_equations);
  EXPECT_TRUE(written.has_value());
  return written.has_value();
}

TEST(PressureLadder, OwnWeightsNotFinite_OnGpuReportsTheCpuFailure) {
  // A build stage that offers keys: two coarse cells of rung 1 have an own weight that is not finite, one in each blob.
  // The GPU reports the failure the CPU does (the first blob's cell), through the status read and the second launch of
  // its stage.
  Case scene_case;
  ASSERT_TRUE(BuildMixedSizeCase(false, 0, scene_case));
  ASSERT_TRUE(ApplyInfiniteSqueezeToLastEquationOfEachBlob(
      ToPressureArrays(*scene_case.cpu_scene->held.buffers),
      scene_case.cpu_equations
  ));
  ASSERT_TRUE(ApplyInfiniteSqueezeToLastEquationOfEachBlob(
      ToPressureArrays(*scene_case.mirror->held.buffers),
      scene_case.gpu_equations
  ));
  const auto cpu = BuildPressureLadder(scene_case.cpu_equations, nullptr, *scene_case.cpu_scene->held.buffers);
  const auto gpu = BuildPressureLadder(scene_case.gpu_equations, nullptr, *scene_case.mirror->held.buffers);
  ASSERT_FALSE(cpu.has_value());
  ASSERT_FALSE(gpu.has_value());
  EXPECT_EQ(cpu.error().error, PressureError::kNotFinite);
  EXPECT_EQ(gpu.error().error, cpu.error().error);
  EXPECT_EQ(gpu.error().cell_index.value, cpu.error().cell_index.value);
  EXPECT_EQ(gpu.error().cell_index.value, scene_case.cpu_equations.blobs[0].first_cell_index.value);
  // The failed build leaves no ladder on either side.
  EXPECT_EQ(ToPressureArrays(*scene_case.mirror->held.buffers).built_ladder.equations_build_number, 0U);
}

TEST(PressureLadder, DirectSolveRoomRunningOut_OnGpuMatchesCpu) {
  // The room holds the factor of the first blob and no more, so the second blob has no factor and gets one weighted
  // Jacobi pass down and one up at its terminal rung. The room's prefix rule and the pass of such a blob are the CPU's.
  Case sizing_case;
  ASSERT_TRUE(BuildMixedSizeCase(false, 0, sizing_case));
  const SideResult sizing = BuildSideResult(sizing_case, false);
  ASSERT_GE(sizing.rung_count, 2);
  const PressureArrays& sizing_arrays = ToPressureArrays(*sizing_case.cpu_scene->held.buffers);
  ASSERT_EQ(sizing_case.cpu_equations.blobs.size(), 2U);
  std::vector<std::uint32_t> values;
  for (std::uint32_t blob = 0; blob < 2; ++blob) {
    const std::uint32_t unknown_count = ComputeUnknownCountOfBlob(
        sizing_arrays.ladder_blob_ends.data()[blob].cell_count,
        sizing_case.cpu_equations.blobs[blob].blob_class
    );
    values.push_back(unknown_count * unknown_count);
  }
  ASSERT_GT(values[0], 0U);
  ASSERT_GT(values[1], 0U);
  Case scene_case;
  ASSERT_TRUE(BuildMixedSizeCase(false, values[0], scene_case));
  const SideResult cpu = BuildSideResult(scene_case, false);
  const SideResult gpu = BuildSideResult(scene_case, true);
  ASSERT_GE(cpu.rung_count, 2);
  ASSERT_EQ(cpu.rung_count, gpu.rung_count);
  const PressureArrays& cpu_arrays = ToPressureArrays(*scene_case.cpu_scene->held.buffers);
  EXPECT_EQ(cpu_arrays.built_ladder.blobs_without_direct_solve, 1U);
  EXPECT_EQ(cpu_arrays.built_ladder.direct_solve_values_used, values[0]);
  CheckSameLadder(cpu_arrays, ToPressureArrays(*scene_case.mirror->held.buffers), scene_case.name + ", room out");
  ASSERT_EQ(cpu.result.size(), gpu.result.size());
  CheckSameDoubles(cpu.result, gpu.result, cpu.result.size(), "pass result, room out");
}

TEST(PressureLadder, ArrayOnTheCpuBesideBuffersOnTheGpu_IsRunOnCallFailed) {
  std::vector<std::unique_ptr<Case>> cases = BuildCases();
  ASSERT_EQ(cases.size(), 3U);
  Case& scene_case = *cases[0];
  const SideResult gpu_ladder = BuildSideResult(scene_case, true);
  ASSERT_GE(gpu_ladder.rung_count, 2);
  auto cpu_input = BuildHeldCellValues<double>(scene_case.cpu_grid->grid, 0.0);
  auto cpu_output = BuildHeldCellValues<double>(scene_case.cpu_grid->grid, 0.0);
  ASSERT_TRUE(cpu_input.has_value() && cpu_output.has_value());
  const auto applied = ApplyPressureLadder(
      scene_case.gpu_equations,
      cpu_input->values,
      cpu_output->values,
      *scene_case.mirror->held.buffers
  );
  ASSERT_FALSE(applied.has_value());
  EXPECT_EQ(applied.error().error, PressureError::kRunOnCallFailed);
}

TEST(PressureLadder, StackOfTheGpuFunctions_IsWrittenToTheNotes) {
  std::uint64_t largest_bytes = 0;
  ASSERT_EQ(ReadLadderStackOnGpu(&largest_bytes), RunOnCallStatus::kDone);
  std::cout << "The pressure ladder: the GPU function that keeps the most local memory keeps " << largest_bytes
            << " bytes per thread\n";
  WriteResultNote(
      "The pressure ladder on the GPU: the most local memory per thread of its GPU functions is "
      + std::to_string(largest_bytes) + " bytes; the driver's default stack is 1024"
  );
  EXPECT_LE(largest_bytes, kLadderStackBytes);
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::pressure
