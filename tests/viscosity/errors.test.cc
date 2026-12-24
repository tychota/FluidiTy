// Functional tests of the viscosity errors: one case for each ViscosityError value that a call can return, each checked
// at the joint solve (SolveViscosityAndPressure) where the value can come from there, and cancel tests.
//
// Every failure of the joint solve leaves every output as it was and the mark at 0: the pressure, the velocity after
// pressure, the blocking faces' velocities, the sealed gas pressures, the near faces' w and the free solids' motion.
// Each case fills all six arrays with one pattern of distinct values (the arrays of a caller hold something before the
// call) and compares every bit after the failure. A case whose value no joint solve can return (a capability check, a
// buffer build, a pass called alone) checks what that call writes instead, and says so.
//
// The scenes are the shear channel with n 16 (2 x 2 x 16 cells) and the coupled terms scene (8 cells: the sealed gas
// blob, the near material face, the free plate): viscosity's own scene with every coupled term, not the scenes of
// pressure's BuildCoupledScenes().

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/check_can_run_on.h"
#include "fluidity/base/memory_count.h"
#include "fluidity/base/ordered_sums.h"
#include "fluidity/base/run_memory.h"
#include "fluidity/base/run_on.h"
#include "fluidity/base/stable_order.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_values.h"
#include "fluidity/pressure/pressure_buffers_access.h"
#include "fluidity/pressure/pressure_equation_types.h"
#include "fluidity/pressure/pressure_equations.h"
#include "fluidity/pressure/pressure_solve.h"
#include "fluidity/viscosity/rate_points.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/velocity_solve.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_capability.h"
#include "fluidity/viscosity/viscosity_error.h"
#include "fluidity/viscosity/viscosity_passes.h"
#include "fluidity/viscosity/viscous_solid_types.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

using testing::BuildHeldSolvedArrays;
using testing::BuildRatePointFixture;
using testing::HeldSolvedArrays;
using testing::RatePointFixture;

constexpr std::uint64_t kStaleMark = 99;  // A mark left by an earlier call.
constexpr int kChannelCellCount = 16;  // Cells across the channel, so 2 x 2 x 16 cells.
constexpr double kCoupledViscosity = 50.0;  // Pa s, the coupled terms scene's.

// A scene, its fixture and the arrays of a joint solve. Held by a unique_ptr: the arrays point into it.
struct ErrorRun {
  std::unique_ptr<RatePointFixture> fixture;
  std::unique_ptr<HeldSolvedArrays> solved;
};

std::unique_ptr<ErrorRun> BuildRunOfFixture(std::unique_ptr<RatePointFixture> fixture) {
  if (fixture == nullptr) {
    ADD_FAILURE() << "the scene did not build";
    return nullptr;
  }
  auto run = std::make_unique<ErrorRun>();
  run->fixture = std::move(fixture);
  run->solved = BuildHeldSolvedArrays(*run->fixture);
  if (run->solved == nullptr) {
    ADD_FAILURE() << "the solved arrays did not build";
    return nullptr;
  }
  return run;
}

// The shear channel of 2 x 2 x 16 cells between the fixed base and the plate at 1 m/s, its two x ends given at u = z.
std::unique_ptr<ErrorRun> BuildChannelRun() {
  return BuildRunOfFixture(BuildRatePointFixture(
      testing::ShearChannelSettings{
          .n = kChannelCellCount,
          .top_speed = 1.0,
          .profile = [](double height) {
            return height;
          },
      }
  ));
}

// The coupled terms scene with every term: the sealed gas blob, the near material face, the free plate.
std::unique_ptr<ErrorRun> BuildCoupledRun() {
  std::unique_ptr<RatePointFixture> fixture = BuildRatePointFixture(testing::CoupledTermsSceneSettings{});
  if (fixture != nullptr) {
    testing::ApplyLiquidViscosity(*fixture, kCoupledViscosity);
  }
  return BuildRunOfFixture(std::move(fixture));
}

// Expects the four coupled output arrays of the run to hold values, so that "untouched" says something about them.
void CheckCoupledSpansHoldValues(const ErrorRun& run) {
  EXPECT_GT(run.solved->arrays.sealed_gas_pressure.size(), 0U);
  EXPECT_GT(run.solved->arrays.blocking_material_velocity_after_pressure.size(), 0U);
  EXPECT_GT(run.solved->extra.material_face_velocity_after_solve.size(), 0U);
  EXPECT_GT(run.solved->extra.free_solid_motion.size(), 0U);
}

// Calls `visit` with every value of every output array of the run, in a fixed order: the pressure, the velocity after
// pressure, the blocking faces' velocities, the sealed gas pressures, the near faces' w, the free solids' motion.
void ApplyToOutputValues(ErrorRun& run, const std::function<void(double&)>& visit) {
  pressure::SolvedArrays& outputs = run.solved->arrays;
  const std::size_t cell_places = std::size_t{outputs.pressure->block_count()} * grid::kCellPlacesPerBlock;
  const std::size_t face_places =
      std::size_t{outputs.velocity_after_pressure->block_count()} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < cell_places; ++place) {
    visit(outputs.pressure->data()[place]);
  }
  for (std::size_t place = 0; place < face_places; ++place) {
    visit(outputs.velocity_after_pressure->data()[place]);
  }
  for (double& value : outputs.blocking_material_velocity_after_pressure) {
    visit(value);
  }
  for (double& value : outputs.sealed_gas_pressure) {
    visit(value);
  }
  for (double& value : run.solved->extra.material_face_velocity_after_solve) {
    visit(value);
  }
  for (double& value : run.solved->extra.free_solid_motion) {
    visit(value);
  }
}

// The value the pattern puts at position `position` of the outputs: finite, distinct from its neighbours and from any
// number a solve writes in these scenes.
double ComputePatternValue(std::size_t position) {
  return 7.0 + (0.5 * static_cast<double>(position));
}

// What a caller's arrays hold before a call: every output value is its pattern value and the mark is stale.
class OutputPattern {
 public:
  explicit OutputPattern(ErrorRun& run) : run_(run) {
    std::size_t position = 0;
    ApplyToOutputValues(run_, [&position](double& value) {
      value = ComputePatternValue(position);
      ++position;
    });
    run_.solved->arrays.step_try = kStaleMark;
    stray_ = std::vector<double>(kStrayValueCount);
    for (std::size_t value = 0; value < stray_.size(); ++value) {
      stray_[value] = ComputePatternValue(value);
    }
  }

  // A span of `count` values that a case hands in as an output of the wrong size. Checked with the outputs.
  std::span<double> FindStray(std::size_t count) {
    return {stray_.data(), count};
  }

  // Whether every output value and every stray value holds its pattern bits.
  void ExpectUntouched() {
    std::size_t position = 0;
    std::size_t changed_count = 0;
    ApplyToOutputValues(run_, [&position, &changed_count](double& value) {
      changed_count +=
          std::bit_cast<std::uint64_t>(value) != std::bit_cast<std::uint64_t>(ComputePatternValue(position)) ? 1 : 0;
      ++position;
    });
    EXPECT_EQ(changed_count, 0U) << changed_count << " of " << position << " output values changed";
    for (std::size_t value = 0; value < stray_.size(); ++value) {
      EXPECT_EQ(std::bit_cast<std::uint64_t>(stray_[value]), std::bit_cast<std::uint64_t>(ComputePatternValue(value)))
          << "stray value " << value;
    }
  }

 private:
  static constexpr std::size_t kStrayValueCount = 16;
  ErrorRun& run_;
  std::vector<double> stray_;
};

// Everything one call of the joint solve is given. A case changes the parts before the call: the inputs and the
// outputs are copies of the run's, the equations copy is there for the cases that change the equations.
struct CallParts {
  ViscosityInputs inputs;
  ViscositySettings settings;
  pressure::SolvedArrays outputs;
  ViscousCouplingArrays extra;
  pressure::PressureEquations equations;
  std::atomic<bool> cancel_requested{false};
  bool is_cancel_given = false;

  // Takes the inputs from the scene of `run` as it is now (a case that changed the scene calls it again).
  void ApplyInputsOf(const ErrorRun& run) {
    inputs = run.fixture->ToViscosityInputs();
    equations = run.fixture->scene->equations;
  }
};

std::unique_ptr<CallParts> BuildCallParts(const ErrorRun& run) {
  auto parts = std::make_unique<CallParts>();
  parts->ApplyInputsOf(run);
  parts->outputs = run.solved->arrays;
  parts->extra = run.solved->extra;
  return parts;
}

std::expected<ViscosityResult, ViscosityFailure> SolveParts(ErrorRun& run, CallParts& parts) {
  parts.outputs.step_try = kStaleMark;
  return SolveViscosityAndPressure(
      parts.inputs,
      parts.settings,
      parts.is_cancel_given ? &parts.cancel_requested : nullptr,
      run.fixture->buffers(),
      parts.outputs,
      parts.extra
  );
}

// Fills the outputs of `run` with the pattern, calls the joint solve with `parts`, and expects the failure `error`, the
// outputs as they were and the mark 0 in the copy of the arrays that the call was given (the run's own mark is then set
// from the copy's, so the pattern check reads the same arrays).
ViscosityFailure SolveExpectingFailure(ErrorRun& run, CallParts& parts, ViscosityError error) {
  OutputPattern pattern(run);
  const std::expected<ViscosityResult, ViscosityFailure> result = SolveParts(run, parts);
  if (result.has_value()) {
    ADD_FAILURE() << "the solve succeeded; expected error " << static_cast<int>(error);
    return {};
  }
  EXPECT_EQ(result.error().error, error);
  EXPECT_EQ(parts.outputs.step_try, 0U);
  run.solved->arrays.step_try = parts.outputs.step_try;
  pattern.ExpectUntouched();
  return result.error();
}

// ---- kBadInput ----

// One way to make the inputs of a call bad. `change` runs on the run and the parts of a fresh scene.
struct CallCase {
  const char* name = "";
  std::function<void(ErrorRun& run, CallParts& parts, OutputPattern& pattern)> change;
};

CallCase BuildCase(const char* name, std::function<void(ErrorRun&, CallParts&, OutputPattern&)> change) {
  return CallCase{.name = name, .change = std::move(change)};
}

// The cases that both scenes can take: a pointer that must not be null, a setting out of range, an input of the
// wrong kind or an output that is an input.
std::vector<CallCase> BuildCommonBadInputCases() {
  return {
      BuildCase(
          "null equations",
          [](ErrorRun&, CallParts& parts, OutputPattern&) {
            parts.inputs.pressure_equations = nullptr;
          }
      ),
      BuildCase(
          "null pressure buffers",
          [](ErrorRun&, CallParts& parts, OutputPattern&) {
            parts.inputs.pressure_buffers = nullptr;
          }
      ),
      BuildCase(
          "null grid",
          [](ErrorRun&, CallParts& parts, OutputPattern&) {
            parts.inputs.rate_point_inputs.grid = nullptr;
          }
      ),
      BuildCase(
          "null geometry",
          [](ErrorRun&, CallParts& parts, OutputPattern&) {
            parts.inputs.rate_point_inputs.geometry = nullptr;
          }
      ),
      BuildCase(
          "null velocity before pressure",
          [](ErrorRun&, CallParts& parts, OutputPattern&) {
            parts.inputs.rate_point_inputs.velocity_before_pressure = nullptr;
          }
      ),
      BuildCase(
          "null pressure output",
          [](ErrorRun&, CallParts& parts, OutputPattern&) {
            parts.outputs.pressure = nullptr;
          }
      ),
      BuildCase(
          "null velocity output",
          [](ErrorRun&, CallParts& parts, OutputPattern&) {
            parts.outputs.velocity_after_pressure = nullptr;
          }
      ),
      BuildCase(
          "null cell_eighths",
          [](ErrorRun& run, CallParts&, OutputPattern&) {
            run.fixture->geometry.cell_eighths = nullptr;
          }
      ),
      BuildCase(
          "null face_piece_centres",
          [](ErrorRun& run, CallParts&, OutputPattern&) {
            run.fixture->geometry.face_piece_centres = nullptr;
          }
      ),
      BuildCase(
          "block_range one block short",
          [](ErrorRun&, CallParts& parts, OutputPattern&) {
            parts.inputs.rate_point_inputs.block_range.block_count -= 1;
          }
      ),
      BuildCase(
          "block_range starting at block 1",
          [](ErrorRun&, CallParts& parts, OutputPattern&) {
            parts.inputs.rate_point_inputs.block_range.first_block = 1;
          }
      ),
      BuildCase(
          "face inertia given",
          [](ErrorRun& run, CallParts& parts, OutputPattern&) {
            parts.inputs.rate_point_inputs.face_inertia = run.fixture->face_inertia_values();
          }
      ),
      BuildCase(
          "max_pressure_iterations 0",
          [](ErrorRun&, CallParts& parts, OutputPattern&) {
            parts.settings.max_pressure_iterations = 0;
          }
      ),
      BuildCase(
          "kept_response_count 0",
          [](ErrorRun&, CallParts& parts, OutputPattern&) {
            parts.settings.kept_response_count = 0;
          }
      ),
      BuildCase(
          "kept_response_count above 32",
          [](ErrorRun&, CallParts& parts, OutputPattern&) {
            parts.settings.kept_response_count = kKeptDirectionCount + 1;
          }
      ),
      BuildCase(
          "inner solve max_iterations 0",
          [](ErrorRun&, CallParts& parts, OutputPattern&) {
            parts.settings.velocity_solve.max_iterations = 0;
          }
      ),
      BuildCase(
          "inner solve tolerance 0",
          [](ErrorRun&, CallParts& parts, OutputPattern&) {
            parts.settings.velocity_solve.tolerance = 0.0;
          }
      ),
      BuildCase(
          "inner solve tolerance 1",
          [](ErrorRun&, CallParts& parts, OutputPattern&) {
            parts.settings.velocity_solve.tolerance = 1.0;
          }
      ),
      BuildCase(
          "velocity before pressure is not the equations' array",
          [](ErrorRun& run, CallParts& parts, OutputPattern&) {
            parts.inputs.rate_point_inputs.velocity_before_pressure = &run.fixture->buffers().arrays().momentum;
          }
      ),
      BuildCase(
          "velocity output is the velocity before pressure",
          [](ErrorRun& run, CallParts& parts, OutputPattern&) {
            parts.outputs.velocity_after_pressure = &run.fixture->velocity_before_pressure();
          }
      ),
      BuildCase(
          "velocity output is a work array of the buffers",
          [](ErrorRun& run, CallParts& parts, OutputPattern&) {
            parts.outputs.velocity_after_pressure = &run.fixture->buffers().arrays().candidate_velocity;
          }
      ),
      BuildCase(
          "pressure output is a work array of the buffers",
          [](ErrorRun& run, CallParts& parts, OutputPattern&) {
            parts.outputs.pressure = &run.fixture->buffers().arrays().pressure_candidate;
          }
      ),
      BuildCase(
          "blocking_material_faces of the wrong size",
          [](ErrorRun&, CallParts& parts, OutputPattern&) {
            static const std::array<pressure::BlockingMaterialFace, 2> two_faces{};
            parts.inputs.blocking_material_faces = std::span<const pressure::BlockingMaterialFace>(two_faces);
          }
      ),
      BuildCase(
          "blocking velocity output of the wrong size",
          [](ErrorRun&, CallParts& parts, OutputPattern& pattern) {
            parts.outputs.blocking_material_velocity_after_pressure = pattern.FindStray(3);
          }
      ),
      BuildCase(
          "sealed gas pressure output of the wrong size",
          [](ErrorRun&, CallParts& parts, OutputPattern& pattern) {
            parts.outputs.sealed_gas_pressure = pattern.FindStray(3);
          }
      ),
      BuildCase(
          "near face velocity output of the wrong size",
          [](ErrorRun&, CallParts& parts, OutputPattern& pattern) {
            parts.extra.material_face_velocity_after_solve = pattern.FindStray(3);
          }
      ),
      BuildCase(
          "free solid motion output of the wrong size",
          [](ErrorRun&, CallParts& parts, OutputPattern& pattern) {
            parts.extra.free_solid_motion = pattern.FindStray(7);
          }
      ),
      BuildCase(
          "free solid motion given to the rate points",
          [](ErrorRun&, CallParts& parts, OutputPattern& pattern) {
            parts.inputs.rate_point_inputs.free_solid_motion_before_pressure = pattern.FindStray(6);
          }
      ),
      BuildCase(
          "negative ingredient viscosity",
          [](ErrorRun& run, CallParts& parts, OutputPattern&) {
            run.fixture->ingredient_viscosity = {-1.0};
            parts.ApplyInputsOf(run);
          }
      ),
      BuildCase(
          "NaN ingredient viscosity",
          [](ErrorRun& run, CallParts& parts, OutputPattern&) {
            run.fixture->ingredient_viscosity = {std::numeric_limits<double>::quiet_NaN()};
            parts.ApplyInputsOf(run);
          }
      ),
      BuildCase(
          "no cell amounts",
          [](ErrorRun& run, CallParts& parts, OutputPattern&) {
            run.fixture->amounts_pointer = nullptr;
            parts.ApplyInputsOf(run);
          }
      ),
      BuildCase(
          "step duration 0",
          [](ErrorRun& run, CallParts& parts, OutputPattern&) {
            run.fixture->scene->step_duration = 0.0;
            parts.ApplyInputsOf(run);
          }
      ),
      BuildCase("step duration NaN", [](ErrorRun& run, CallParts& parts, OutputPattern&) {
        run.fixture->scene->step_duration = std::numeric_limits<double>::quiet_NaN();
        parts.ApplyInputsOf(run);
      }),
  };
}

// The slip lengths: one for each solid or none.
std::vector<CallCase> BuildSlipLengthCases() {
  return {
      BuildCase(
          "slip length span one short",
          [](ErrorRun& run, CallParts& parts, OutputPattern&) {
            run.fixture->scene->solid_slip_length.pop_back();
            parts.ApplyInputsOf(run);
          }
      ),
      BuildCase(
          "slip length span one long",
          [](ErrorRun& run, CallParts& parts, OutputPattern&) {
            run.fixture->scene->solid_slip_length.push_back(0.0);
            parts.ApplyInputsOf(run);
          }
      ),
      BuildCase(
          "negative slip length",
          [](ErrorRun& run, CallParts& parts, OutputPattern&) {
            run.fixture->scene->solid_slip_length.back() = -1.0;
            parts.ApplyInputsOf(run);
          }
      ),
      BuildCase("NaN slip length", [](ErrorRun& run, CallParts& parts, OutputPattern&) {
        run.fixture->scene->solid_slip_length.back() = std::numeric_limits<double>::quiet_NaN();
        parts.ApplyInputsOf(run);
      }),
  };
}

// The cases of the coupled terms scene: the one-source rule of the near face against its blocking face, the free
// solid's own values, and the coupling spans, each of which the channel has no term for.
std::vector<CallCase> BuildCoupledBadInputCases() {
  const auto change_near_face = [](double ViscousMaterialFace::* field, double new_value) {
    return [field, new_value](ErrorRun& run, CallParts& parts, OutputPattern&) {
      run.fixture->scene->material_faces[0].*field = new_value;
      parts.ApplyInputsOf(run);
    };
  };
  return {
      BuildCase(
          "near face with another face mass than its blocking face",
          [change_near_face](ErrorRun& run, CallParts& parts, OutputPattern& pattern) {
            change_near_face(&ViscousMaterialFace::face_mass, run.fixture->scene->material_faces[0].face_mass * 1.0001)(
                run,
                parts,
                pattern
            );
          }
      ),
      BuildCase(
          "near face with another velocity before pressure than its blocking face",
          [change_near_face](ErrorRun& run, CallParts& parts, OutputPattern& pattern) {
            const double changed_velocity_before_pressure =
                run.fixture->scene->material_faces[0].velocity_before_pressure + 1e-9;
            change_near_face(&ViscousMaterialFace::velocity_before_pressure, changed_velocity_before_pressure)(
                run,
                parts,
                pattern
            );
          }
      ),
      BuildCase(
          "near face with another blocked area than its blocking face",
          [change_near_face](ErrorRun& run, CallParts& parts, OutputPattern& pattern) {
            const double halved_blocked_area = run.fixture->scene->material_faces[0].blocked_area * 0.5;
            change_near_face(&ViscousMaterialFace::blocked_area, halved_blocked_area)(run, parts, pattern);
          }
      ),
      BuildCase(
          "near face with another coverage volume rate than its blocking face",
          [change_near_face](ErrorRun& run, CallParts& parts, OutputPattern& pattern) {
            const double changed_coverage_volume_rate =
                run.fixture->scene->material_faces[0].coverage_volume_rate + 1e-9;
            change_near_face(&ViscousMaterialFace::coverage_volume_rate, changed_coverage_volume_rate)(
                run,
                parts,
                pattern
            );
          }
      ),
      BuildCase(
          "near face pointing past the blocking faces",
          [](ErrorRun& run, CallParts& parts, OutputPattern&) {
            run.fixture->scene->material_faces[0].blocking_face_index = 3;
            parts.ApplyInputsOf(run);
          }
      ),
      BuildCase(
          "near face with a mass of 0",
          [change_near_face](ErrorRun& run, CallParts& parts, OutputPattern& pattern) {
            change_near_face(&ViscousMaterialFace::face_mass, 0.0)(run, parts, pattern);
          }
      ),
      BuildCase(
          "blocking face on another piece than its near face",
          [](ErrorRun& run, CallParts& parts, OutputPattern&) {
            std::vector<pressure::BlockingMaterialFace>& blocking_faces = run.fixture->scene->blocking_faces;
            blocking_faces[0].face_piece_index.value = run.fixture->scene->material_faces[0].face_piece_index.value + 1;
            parts.ApplyInputsOf(run);
          }
      ),
      BuildCase(
          "blocking face that no near face points at",
          [](ErrorRun& run, CallParts& parts, OutputPattern& pattern) {
            std::vector<pressure::BlockingMaterialFace>& blocking_faces = run.fixture->scene->blocking_faces;
            blocking_faces.push_back(blocking_faces[0]);
            blocking_faces[1].material_set = 1;
            parts.ApplyInputsOf(run);
            parts.equations.blocking_material_face_count = 2;
            parts.inputs.pressure_equations = &parts.equations;
            parts.outputs.blocking_material_velocity_after_pressure = pattern.FindStray(2);
          }
      ),
      BuildCase(
          "free solid with a slip length",
          [](ErrorRun& run, CallParts& parts, OutputPattern&) {
            run.fixture->scene->solid_slip_length[run.fixture->scene->free_solids[0].solid_entry] = 0.5;
            parts.ApplyInputsOf(run);
          }
      ),
      BuildCase(
          "free solid with a mass of 0",
          [](ErrorRun& run, CallParts& parts, OutputPattern&) {
            run.fixture->scene->free_solids[0].mass = 0.0;
            parts.ApplyInputsOf(run);
          }
      ),
      BuildCase(
          "free solid naming a solid past the list",
          [](ErrorRun& run, CallParts& parts, OutputPattern&) {
            run.fixture->scene->free_solids[0].solid_entry = 99;
            parts.ApplyInputsOf(run);
          }
      ),
      BuildCase(
          "blocking velocity output one short",
          [](ErrorRun& run, CallParts& parts, OutputPattern&) {
            parts.outputs.blocking_material_velocity_after_pressure =
                run.solved->arrays.blocking_material_velocity_after_pressure.first(0);
          }
      ),
      BuildCase(
          "sealed gas pressure output one short",
          [](ErrorRun& run, CallParts& parts, OutputPattern&) {
            parts.outputs.sealed_gas_pressure = run.solved->arrays.sealed_gas_pressure.first(0);
          }
      ),
      BuildCase(
          "near face velocity output one short",
          [](ErrorRun& run, CallParts& parts, OutputPattern&) {
            parts.extra.material_face_velocity_after_solve =
                run.solved->extra.material_face_velocity_after_solve.first(0);
          }
      ),
      BuildCase(
          "free solid motion output five values",
          [](ErrorRun& run, CallParts& parts, OutputPattern&) {
            parts.extra.free_solid_motion = run.solved->extra.free_solid_motion.first(5);
          }
      ),
      BuildCase(
          "equations with one blocking face more",
          [](ErrorRun&, CallParts& parts, OutputPattern&) {
            parts.equations.blocking_material_face_count += 1;
            parts.inputs.pressure_equations = &parts.equations;
          }
      ),
      BuildCase(
          "equations with one sealed gas blob more",
          [](ErrorRun&, CallParts& parts, OutputPattern&) {
            parts.equations.sealed_gas_blob_count += 1;
            parts.inputs.pressure_equations = &parts.equations;
          }
      ),
      BuildCase("equations with a motion of five numbers", [](ErrorRun&, CallParts& parts, OutputPattern&) {
        parts.equations.free_solid_motion_before_pressure = parts.equations.free_solid_motion_before_pressure.first(5);
        parts.inputs.pressure_equations = &parts.equations;
      }),
  };
}

// Runs each case on a fresh scene of `build_run`: the failure is `error`, the outputs are as they were, the mark is 0.
void CheckEveryCaseFails(
    const std::function<std::unique_ptr<ErrorRun>()>& build_run,
    const std::vector<CallCase>& cases,
    ViscosityError error
) {
  for (const CallCase& bad_case : cases) {
    SCOPED_TRACE(bad_case.name);
    const std::unique_ptr<ErrorRun> run = build_run();
    ASSERT_NE(run, nullptr);
    const std::unique_ptr<CallParts> parts = BuildCallParts(*run);
    OutputPattern pattern(*run);
    bad_case.change(*run, *parts, pattern);
    const std::expected<ViscosityResult, ViscosityFailure> result = SolveParts(*run, *parts);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().error, error);
    EXPECT_EQ(parts->outputs.step_try, 0U);
    pattern.ExpectUntouched();
  }
}

TEST(ViscosityErrors, EachBadInputOfTheChannel_IsBadInput) {
  CheckEveryCaseFails(BuildChannelRun, BuildCommonBadInputCases(), ViscosityError::kBadInput);
}

TEST(ViscosityErrors, NullCellEighths_IsBadInput) {
  const std::unique_ptr<ErrorRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  run->fixture->geometry.cell_eighths = nullptr;
  const std::unique_ptr<CallParts> parts = BuildCallParts(*run);
  SolveExpectingFailure(*run, *parts, ViscosityError::kBadInput);
}

TEST(ViscosityErrors, BlockRangeShortOfTheGrid_IsBadInput) {
  const std::unique_ptr<ErrorRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  const std::unique_ptr<CallParts> parts = BuildCallParts(*run);
  const grid::CellBlockRange whole = parts->inputs.rate_point_inputs.block_range;
  ASSERT_GE(whole.block_count, 1U);
  parts->inputs.rate_point_inputs.block_range = {.first_block = 0, .block_count = whole.block_count - 1};
  SolveExpectingFailure(*run, *parts, ViscosityError::kBadInput);
}

TEST(ViscosityErrors, SlipLengthSpanWrongSizeOrNegative_IsBadInput) {
  CheckEveryCaseFails(BuildChannelRun, BuildSlipLengthCases(), ViscosityError::kBadInput);
}

TEST(ViscosityErrors, EachBadInputOfTheCoupledScene_IsBadInput) {
  CheckEveryCaseFails(BuildCoupledRun, BuildCoupledBadInputCases(), ViscosityError::kBadInput);
  CheckEveryCaseFails(BuildCoupledRun, BuildCommonBadInputCases(), ViscosityError::kBadInput);
}

// ---- kWrongGridVersion ----

// The cases of an input that is bound to another grid than the equations' and the arrays'.
std::vector<CallCase> BuildWrongGridVersionCases() {
  return {
      BuildCase(
          "equations of another grid version",
          [](ErrorRun&, CallParts& parts, OutputPattern&) {
            parts.equations.grid_version.value += 1;
            parts.inputs.pressure_equations = &parts.equations;
          }
      ),
      BuildCase(
          "geometry of another grid version",
          [](ErrorRun& run, CallParts&, OutputPattern&) {
            run.fixture->geometry.grid_version.value += 1;
          }
      ),
      BuildCase(
          "cell amounts of another grid version",
          [](ErrorRun& run, CallParts&, OutputPattern&) {
            run.fixture->held_amounts.amounts.grid_version.value += 1;
          }
      ),
      BuildCase("velocity before pressure bound to no grid", [](ErrorRun&, CallParts& parts, OutputPattern&) {
        static const grid::FaceValues<double> unbound_values;
        parts.equations.velocity_before_pressure = &unbound_values;
        parts.inputs.pressure_equations = &parts.equations;
        parts.inputs.rate_point_inputs.velocity_before_pressure = &unbound_values;
      }),
  };
}

TEST(ViscosityErrors, EachInputOfAnotherGrid_IsWrongGridVersion) {
  CheckEveryCaseFails(BuildChannelRun, BuildWrongGridVersionCases(), ViscosityError::kWrongGridVersion);
  CheckEveryCaseFails(BuildCoupledRun, BuildWrongGridVersionCases(), ViscosityError::kWrongGridVersion);
}

TEST(ViscosityErrors, OutputsOfAnotherGrid_AreWrongGridVersion) {
  const std::unique_ptr<ErrorRun> run = BuildChannelRun();
  const std::unique_ptr<ErrorRun> other =
      BuildRunOfFixture(BuildRatePointFixture(testing::ShearChannelSettings{.n = 8, .profile = nullptr}));
  ASSERT_NE(run, nullptr);
  ASSERT_NE(other, nullptr);
  const std::unique_ptr<CallParts> parts = BuildCallParts(*run);
  OutputPattern pattern(*run);
  // The arrays of the other grid are the call's outputs, so its pattern is the one checked as well.
  parts->outputs = other->solved->arrays;
  OutputPattern other_pattern(*other);
  const std::expected<ViscosityResult, ViscosityFailure> result = SolveParts(*run, *parts);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, ViscosityError::kWrongGridVersion);
  EXPECT_EQ(parts->outputs.step_try, 0U);
  other_pattern.ExpectUntouched();
  pattern.ExpectUntouched();
}

// ---- kWrongStageOrder ----

std::vector<CallCase> BuildWrongStageOrderCases() {
  return {
      BuildCase(
          "geometry mark 0, equations marked",
          [](ErrorRun& run, CallParts&, OutputPattern&) {
            run.fixture->geometry.step_try = 0;
          }
      ),
      BuildCase(
          "equations mark 0, geometry marked",
          [](ErrorRun&, CallParts& parts, OutputPattern&) {
            parts.equations.step_try = 0;
            parts.inputs.pressure_equations = &parts.equations;
          }
      ),
      BuildCase(
          "equations mark of another try",
          [](ErrorRun&, CallParts& parts, OutputPattern&) {
            parts.equations.step_try += 1;
            parts.inputs.pressure_equations = &parts.equations;
          }
      ),
      BuildCase(
          "geometry and equations both mark 0",
          [](ErrorRun& run, CallParts& parts, OutputPattern&) {
            run.fixture->geometry.step_try = 0;
            parts.equations.step_try = 0;
            parts.inputs.pressure_equations = &parts.equations;
          }
      ),
      BuildCase(
          "geometry and equations both of another try than the geometry's arrays",
          [](ErrorRun& run, CallParts& parts, OutputPattern&) {
            run.fixture->geometry.step_try += 1;
            parts.equations.step_try = run.fixture->geometry.step_try;
            parts.inputs.pressure_equations = &parts.equations;
          }
      ),
      BuildCase(
          "cell amounts mark 0",
          [](ErrorRun& run, CallParts&, OutputPattern&) {
            run.fixture->held_amounts.amounts.step_try = 0;
          }
      ),
      BuildCase(
          "cell amounts mark of another try",
          [](ErrorRun& run, CallParts&, OutputPattern&) {
            run.fixture->held_amounts.amounts.step_try += 1;
          }
      ),
      BuildCase(
          "equations of an earlier build of the pressure buffers",
          [](ErrorRun& run, CallParts& parts, OutputPattern&) {
            const pressure::PressureEquations earlier = run.fixture->scene->equations;
            ASSERT_TRUE(testing::ApplyStepStart(*run.fixture, nullptr).has_value());
            parts.ApplyInputsOf(run);
            parts.equations = earlier;
            parts.inputs.pressure_equations = &parts.equations;
          }
      ),
  };
}

TEST(ViscosityErrors, EachMarkOfZeroOrAnotherTry_IsWrongStageOrder) {
  CheckEveryCaseFails(BuildChannelRun, BuildWrongStageOrderCases(), ViscosityError::kWrongStageOrder);
  CheckEveryCaseFails(BuildCoupledRun, BuildWrongStageOrderCases(), ViscosityError::kWrongStageOrder);
}

// The rate points' mark is written by BuildRatePoints, which the joint solve calls itself, so the joint solve never
// meets a buffer set with no mark: the passes alone read it. A buffer set whose rate points were never built, or whose
// last build failed, holds mark 0.
//
// Design section 7 asks, for each marked input, for a mark of 0 and a mark of another try. The rate points' "mark of
// another try" has no case: a pass takes no step try to compare the mark with (it reads only whether it is 0), and the
// joint solve rebuilds the rate points itself, so no call can meet rate points of another try. The question of whether
// the passes should take the step try is the design's, and is left to the project owner.
TEST(ViscosityErrors, RatePointsNeverBuilt_AreWrongStageOrderInEachPass) {
  const std::unique_ptr<ErrorRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  ASSERT_EQ(run->fixture->buffers().rate_point_step_try(), 0U);
  OutputPattern pattern(*run);
  grid::FaceValues<double>& momentum = *run->solved->arrays.velocity_after_pressure;
  const std::expected<void, ViscosityFailure> momentum_computed = ComputeMomentumFromVelocity(
      run->fixture->buffers(),
      run->fixture->velocity_before_pressure(),
      nullptr,
      nullptr,
      momentum,
      nullptr,
      nullptr
  );
  ASSERT_FALSE(momentum_computed.has_value());
  EXPECT_EQ(momentum_computed.error().error, ViscosityError::kWrongStageOrder);
  const std::expected<double, ViscosityFailure> power_computed =
      ComputePowerLostToViscosity(run->fixture->buffers(), run->fixture->velocity_before_pressure());
  ASSERT_FALSE(power_computed.has_value());
  EXPECT_EQ(power_computed.error().error, ViscosityError::kWrongStageOrder);
  pattern.ExpectUntouched();
  EXPECT_EQ(run->fixture->buffers().rate_point_step_try(), 0U);

  // A failed build leaves the mark at 0 too: a build that succeeded, then one that fails.
  ASSERT_TRUE(testing::ApplyRatePointsAndWorkArrays(*run->fixture).has_value());
  EXPECT_NE(run->fixture->buffers().rate_point_step_try(), 0U);
  run->fixture->geometry.cell_eighths = nullptr;
  ASSERT_FALSE(BuildRatePoints(run->fixture->inputs(), run->fixture->buffers()).has_value());
  EXPECT_EQ(run->fixture->buffers().rate_point_step_try(), 0U);
  const std::expected<double, ViscosityFailure> after_failed_build =
      ComputePowerLostToViscosity(run->fixture->buffers(), run->fixture->velocity_before_pressure());
  ASSERT_FALSE(after_failed_build.has_value());
  EXPECT_EQ(after_failed_build.error().error, ViscosityError::kWrongStageOrder);
}

// ---- kTooFewNearbyFaces ----

// The channel with a size change, whose big cells beside the plate hold fitted shear points (the plate crosses their
// quarters off the planes of their centres), with every connection of the equations at open area 0, so that no face
// is solved: the face inertia the joint solve takes from the equations is 0 everywhere, and a fitted point has no face
// to read.
std::unique_ptr<ErrorRun> BuildChannelWithNoSolvedFace() {
  std::unique_ptr<ErrorRun> run = BuildRunOfFixture(BuildRatePointFixture(
      testing::ShearChannelSettings{
          .layout = testing::SceneLayout::kSizeChange,
          .n = kChannelCellCount,
          .top_speed = 1.0,
          .profile = [](double height) {
            return height;
          },
      }
  ));
  if (run == nullptr) {
    return nullptr;
  }
  const pressure::PressureEquations& equations = run->fixture->scene->equations;
  pressure::PressureArrays& arrays = pressure::ToPressureArrays(run->fixture->pressure_buffers());
  for (std::uint32_t connection = 0; connection < equations.connection_count; ++connection) {
    arrays.connections.data()[connection].open_area = 0.0;
  }
  return run;
}

TEST(ViscosityErrors, FittedCellWithNoSolvedFace_IsTooFewNearbyFaces) {
  const std::unique_ptr<ErrorRun> run = BuildChannelWithNoSolvedFace();
  ASSERT_NE(run, nullptr);
  const std::unique_ptr<CallParts> parts = BuildCallParts(*run);
  const ViscosityFailure failure = SolveExpectingFailure(*run, *parts, ViscosityError::kTooFewNearbyFaces);
  EXPECT_NE(failure.cell_index.value, grid::kNoIndex);
  // The failure is the first one of the build, by cell place: BuildRatePoints on the same scene, given the zero face
  // inertia itself, reports the same cell. That the build reports the smallest cell and not the last is pinned apart
  // from this file, by RatePointPassesInEveryThreadOrder.FitsWithNoFaceToRead_GiveTheCpuFailureWhateverTheOrder (the
  // replay in both orders of the threads).
  ASSERT_TRUE(run->fixture->face_inertia.has_value());
  const std::size_t face_places =
      std::size_t{run->fixture->staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  for (std::size_t place = 0; place < face_places; ++place) {
    run->fixture->face_inertia->values.data()[place] = 0.0;
  }
  const std::expected<void, ViscosityFailure> built = BuildRatePoints(run->fixture->inputs(), run->fixture->buffers());
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kTooFewNearbyFaces);
  EXPECT_EQ(built.error().cell_index.value, failure.cell_index.value);
  EXPECT_EQ(run->fixture->buffers().rate_point_step_try(), 0U);
}

// ---- kLiquidAtEdgeNotConnected ----

// The coupled terms scene without its near material face: cells 1 and 3 are two liquid cells side by side along the
// domain wall, joined by the y face between them. The face piece is then closed by hand in the geometry (open area 0,
// as a free box that fills it would leave it), so the wet quarters around the wall edge, cells 1 and 3 alone, touch
// only through a closed face.
TEST(ViscosityErrors, TwoLiquidCellsAtAWallJoinedOnlyByAClosedFace_IsLiquidAtEdgeNotConnected) {
  const std::unique_ptr<RatePointFixture> with_near_face = BuildRatePointFixture(testing::CoupledTermsSceneSettings{});
  ASSERT_NE(with_near_face, nullptr);
  ASSERT_EQ(with_near_face->scene->material_faces.size(), 1U);
  const grid::FacePlaceIndex face_between_cells_1_and_3 = with_near_face->scene->material_faces[0].face_piece_index;
  const std::unique_ptr<ErrorRun> run =
      BuildRunOfFixture(BuildRatePointFixture(testing::CoupledTermsSceneSettings{.has_near_material_face = false}));
  ASSERT_NE(run, nullptr);
  pressure::ToPressureArrays(run->fixture->pressure_buffers())
      .face_piece_geometry.data()[face_between_cells_1_and_3.value]
      .open_area = 0.0;
  const std::unique_ptr<CallParts> parts = BuildCallParts(*run);
  const ViscosityFailure failure = SolveExpectingFailure(*run, *parts, ViscosityError::kLiquidAtEdgeNotConnected);
  // The edge point at the wall edge is built by cell 0, the lowest cell place among the cells around that edge: the
  // smallest key of the cells whose points fail, which a later failing cell must not replace.
  EXPECT_EQ(failure.cell_index.value, 0U);
}

// ---- kNotFinite ----

TEST(ViscosityErrors, ViscosityTooLargeForADouble_IsNotFinite) {
  const std::unique_ptr<ErrorRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  testing::ApplyLiquidViscosity(*run->fixture, std::numeric_limits<double>::max());
  const std::unique_ptr<CallParts> parts = BuildCallParts(*run);
  const ViscosityFailure failure = SolveExpectingFailure(*run, *parts, ViscosityError::kNotFinite);
  EXPECT_FALSE(std::isfinite(failure.magnitude));
}

// ---- kVelocitySolveDidNotConverge and kPressureSolveDidNotConverge ----

TEST(ViscosityErrors, InnerSolveWithOneIteration_IsVelocitySolveDidNotConverge) {
  const std::unique_ptr<ErrorRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  const std::unique_ptr<CallParts> parts = BuildCallParts(*run);
  parts->settings.velocity_solve.max_iterations = 1;
  const ViscosityFailure failure = SolveExpectingFailure(*run, *parts, ViscosityError::kVelocitySolveDidNotConverge);
  EXPECT_GT(failure.magnitude, failure.limit);
}

TEST(ViscosityErrors, OuterLoopWithOneIteration_IsPressureSolveDidNotConverge) {
  const std::unique_ptr<ErrorRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  const std::unique_ptr<CallParts> parts = BuildCallParts(*run);
  parts->settings.max_pressure_iterations = 1;
  const ViscosityFailure failure = SolveExpectingFailure(*run, *parts, ViscosityError::kPressureSolveDidNotConverge);
  EXPECT_NE(failure.cell_index.value, grid::kNoIndex);
  EXPECT_GT(failure.magnitude, failure.limit);
}

// The same two failures on the coupled scene, whose four coupled spans are not empty: the outer loop ends without the
// coupled outputs written, so the blocking faces' velocities, the near faces' w and the free solids' motion stay too.
TEST(ViscosityErrors, CoupledSceneInnerSolveWithOneIteration_IsVelocitySolveDidNotConverge) {
  const std::unique_ptr<ErrorRun> run = BuildCoupledRun();
  ASSERT_NE(run, nullptr);
  CheckCoupledSpansHoldValues(*run);
  const std::unique_ptr<CallParts> parts = BuildCallParts(*run);
  parts->settings.velocity_solve.max_iterations = 1;
  const ViscosityFailure failure = SolveExpectingFailure(*run, *parts, ViscosityError::kVelocitySolveDidNotConverge);
  EXPECT_GT(failure.magnitude, failure.limit);
}

TEST(ViscosityErrors, CoupledSceneOuterLoopWithOneIteration_IsPressureSolveDidNotConverge) {
  const std::unique_ptr<ErrorRun> run = BuildCoupledRun();
  ASSERT_NE(run, nullptr);
  CheckCoupledSpansHoldValues(*run);
  const std::unique_ptr<CallParts> parts = BuildCallParts(*run);
  parts->settings.max_pressure_iterations = 1;
  const ViscosityFailure failure = SolveExpectingFailure(*run, *parts, ViscosityError::kPressureSolveDidNotConverge);
  EXPECT_NE(failure.cell_index.value, grid::kNoIndex);
  EXPECT_GT(failure.magnitude, failure.limit);
}

// ---- kBuffersTooSmall ----

// Replaces the viscosity buffers of the run with buffers built for the grid of `grid_run` and the room `limits` give
// (the run's own solids, near faces, free solids, blobs and one ingredient unless `limits` says otherwise).
void ApplyBuffersOf(ErrorRun& run, const ErrorRun& grid_run, testing::HeldBufferLimits limits) {
  run.fixture->held_buffers.buffers.reset();
  std::optional<testing::HeldBuffers> held = testing::BuildHeldBuffers(grid_run.fixture->staggered_grid(), limits);
  ASSERT_TRUE(held.has_value());
  run.fixture->held_buffers = std::move(*held);
}

// The room the scene of `run` needs of everything but cells and rate points.
testing::HeldBufferLimits FindSceneLimits(const ErrorRun& run) {
  testing::HeldBufferLimits limits;
  limits.max_solids = static_cast<std::uint32_t>(run.fixture->scene->solids.size());
  limits.max_material_faces = static_cast<std::uint32_t>(run.fixture->scene->material_faces.size());
  limits.max_free_solids = static_cast<std::uint32_t>(run.fixture->scene->free_solids.size());
  limits.max_sealed_gas_blobs = static_cast<std::uint32_t>(run.fixture->scene->sealed_gas_blobs.size());
  return limits;
}

TEST(ViscosityErrors, BuffersWithRoomForOneRatePoint_AreBuffersTooSmall) {
  const std::unique_ptr<ErrorRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  testing::HeldBufferLimits limits = FindSceneLimits(*run);
  limits.max_rate_point_count = 1;
  ApplyBuffersOf(*run, *run, limits);
  const std::unique_ptr<CallParts> parts = BuildCallParts(*run);
  SolveExpectingFailure(*run, *parts, ViscosityError::kBuffersTooSmall);
  EXPECT_EQ(run->fixture->buffers().rate_point_step_try(), 0U);
}

TEST(ViscosityErrors, BuffersBuiltForASmallerGrid_AreBuffersTooSmall) {
  const std::unique_ptr<ErrorRun> run = BuildChannelRun();
  const std::unique_ptr<ErrorRun> smaller =
      BuildRunOfFixture(BuildRatePointFixture(testing::ShearChannelSettings{.n = 4, .profile = nullptr}));
  ASSERT_NE(run, nullptr);
  ASSERT_NE(smaller, nullptr);
  ASSERT_LT(
      smaller->fixture->staggered_grid().counts().cell_blocks,
      run->fixture->staggered_grid().counts().cell_blocks
  );
  ApplyBuffersOf(*run, *smaller, FindSceneLimits(*run));
  const std::unique_ptr<CallParts> parts = BuildCallParts(*run);
  SolveExpectingFailure(*run, *parts, ViscosityError::kBuffersTooSmall);
}

TEST(ViscosityErrors, BuffersWithRoomForNoSealedGasBlob_AreBuffersTooSmall) {
  const std::unique_ptr<ErrorRun> run = BuildCoupledRun();
  ASSERT_NE(run, nullptr);
  testing::HeldBufferLimits limits = FindSceneLimits(*run);
  ASSERT_EQ(limits.max_sealed_gas_blobs, 1U);
  limits.max_sealed_gas_blobs = 0;
  ApplyBuffersOf(*run, *run, limits);
  const std::unique_ptr<CallParts> parts = BuildCallParts(*run);
  const ViscosityFailure failure = SolveExpectingFailure(*run, *parts, ViscosityError::kBuffersTooSmall);
  EXPECT_EQ(failure.magnitude, 1.0);
  EXPECT_EQ(failure.limit, 0.0);
}

TEST(ViscosityErrors, BuffersWithRoomForNoFreeSolid_AreBuffersTooSmall) {
  const std::unique_ptr<ErrorRun> run = BuildCoupledRun();
  ASSERT_NE(run, nullptr);
  testing::HeldBufferLimits limits = FindSceneLimits(*run);
  limits.max_free_solids = 0;
  ApplyBuffersOf(*run, *run, limits);
  const std::unique_ptr<CallParts> parts = BuildCallParts(*run);
  const ViscosityFailure failure = SolveExpectingFailure(*run, *parts, ViscosityError::kBuffersTooSmall);
  EXPECT_EQ(failure.magnitude, 1.0);
  EXPECT_EQ(failure.limit, 0.0);
}

// 10 cell blocks: 640 cells, 2,400 faces; room for a few solids, near faces, free solids and blobs.
ViscosityBufferSettings BuildTenBlockSettings() {
  return {
      .run_on = RunOn::kCpu,
      .max_face_count = 2400,
      .max_cell_count = 640,
      .max_rate_point_count = 100,
      .max_coefficient_count = 300,
      .max_loaded_blocks = 0,
      .max_sealed_gas_blobs = 2,
      .max_material_faces = 3,
      .max_free_solids = 2,
      .max_solids = 4,
      .max_ingredients = 2,
  };
}

// ---- kRunOnCallFailed ----

// A machine that cannot run the GPU holds no GPU array, so the joint solve is never handed one here: viscosity buffers
// asked for the GPU fail before any array exists. With a usable GPU the check of the joint solve itself is reached with
// a GPU array (the test below).
TEST(ViscosityErrors, BuffersOnAGpuThatCannotRun_AreRunOnCallFailed) {
  if (CheckCanRunOn(RunOn::kGpu).has_value()) {
    GTEST_SKIP() << "this machine runs the GPU; the GPU array form of the case is the test below";
  }
  ViscosityBufferSettings settings = BuildTenBlockSettings();
  settings.run_on = RunOn::kGpu;
  std::expected<RunMemory, BufferError> block = BuildRunMemory(RunOn::kCpu, std::size_t{1048576});
  ASSERT_TRUE(block.has_value());
  const std::expected<ViscosityBuffers, ViscosityFailure> built = BuildViscosityBuffers(settings, *block, *block);
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kRunOnCallFailed);
  EXPECT_EQ(block->handed_out_bytes(), 0U);
}

// Compiled everywhere, run only where a GPU can run (GPU machines are the CUDA container's and the owner's): a GPU
// array among the outputs of the joint solve, which is the CPU's.
TEST(ViscosityErrors, OutputOnTheGpu_IsRunOnCallFailed) {
  if (!CheckCanRunOn(RunOn::kGpu).has_value()) {
    GTEST_SKIP() << "this machine has no usable GPU, so no GPU array can be built";
  }
  const std::unique_ptr<ErrorRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  const std::uint32_t block_count = run->fixture->staggered_grid().counts().cell_blocks;
  std::expected<RunMemory, BufferError> memory = BuildRunMemory(
      RunOn::kGpu,
      ComputeRunMemoryPieceBytes(std::size_t{block_count} * grid::kFacePlacesPerBlock * sizeof(double))
  );
  ASSERT_TRUE(memory.has_value());
  std::expected<grid::FaceValues<double>, grid::GridFailure> on_gpu =
      grid::BuildFaceValues<double>(RunOn::kGpu, block_count, *memory);
  ASSERT_TRUE(on_gpu.has_value());
  ASSERT_TRUE(grid::ApplyGridVersion(*on_gpu, run->fixture->staggered_grid()).has_value());
  const std::unique_ptr<CallParts> parts = BuildCallParts(*run);
  parts->outputs.velocity_after_pressure = &*on_gpu;
  SolveExpectingFailure(*run, *parts, ViscosityError::kRunOnCallFailed);
}

// ---- kCancelled ----

TEST(ViscosityErrors, FlagSetBeforeTheCall_IsCancelled) {
  const std::unique_ptr<ErrorRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  const std::unique_ptr<CallParts> parts = BuildCallParts(*run);
  parts->is_cancel_given = true;
  parts->cancel_requested.store(true);
  SolveExpectingFailure(*run, *parts, ViscosityError::kCancelled);
}

// What one call with a callback saw of its inner solves.
struct CancelAfterSolveReport {
  int solves_started = 0;  // The last number the starting callback was told: the last inner solve that began.
  int solves_finished = 0;  // The last number the finished callback was told.
  bool is_flag_set = false;
};

// Calls the joint solve on `run` and sets the cancel flag right after inner solve number `solve_to_cancel_after` has
// finished (0: never). Gives the result and what the callbacks saw: a solve that began is counted even when the call
// throws its result away, so a flag read after a solve instead of before it shows as one more started solve.
std::pair<std::expected<ViscosityResult, ViscosityFailure>, CancelAfterSolveReport>
SolveCancellingAfterSolve(ErrorRun& run, CallParts& parts, int solve_to_cancel_after) {
  CancelAfterSolveReport report;
  parts.is_cancel_given = true;
  parts.cancel_requested.store(false);
  const OnInnerSolveStarting on_inner_solve_starting = [&](int inner_solve_number) {
    report.solves_started = inner_solve_number;
  };
  const OnInnerSolveFinished on_inner_solve_finished = [&](int inner_solve_count) {
    report.solves_finished = inner_solve_count;
    if (inner_solve_count == solve_to_cancel_after) {
      parts.cancel_requested.store(true);
      report.is_flag_set = true;
    }
  };
  parts.outputs.step_try = kStaleMark;
  std::expected<ViscosityResult, ViscosityFailure> result = SolveViscosityAndPressureReportingSolves(
      parts.inputs,
      parts.settings,
      &parts.cancel_requested,
      run.fixture->buffers(),
      parts.outputs,
      parts.extra,
      on_inner_solve_starting,
      on_inner_solve_finished
  );
  return {std::move(result), report};
}

// The flag is read before every inner solve of the outer loop, not once for each outer iteration: set after inner solve
// k has finished, it stops the call before solve k + 1 starts (the starting callback is never told k + 1), whatever k
// is. Each outer iteration has two inner solves, the candidate's (odd k) and the direction's (even k); a read only at
// the top of an outer iteration would let the direction's solve run after the candidate's (k odd) and stop one solve
// late.
TEST(ViscosityErrors, FlagSetDuringTheOuterLoop_StopsBeforeTheNextInnerSolve) {
  const std::unique_ptr<ErrorRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  const std::unique_ptr<CallParts> parts = BuildCallParts(*run);
  // The call that nobody cancels: how many inner solves it has.
  auto [whole, whole_record] = SolveCancellingAfterSolve(*run, *parts, 0);
  ASSERT_TRUE(whole.has_value());
  const int inner_solve_count = whole->velocity_solve_count;
  ASSERT_EQ(whole_record.solves_finished, inner_solve_count);
  ASSERT_EQ(whole_record.solves_started, inner_solve_count);
  ASSERT_GE(whole->pressure_iteration_count, 3) << "the channel needs at least 3 outer iterations for this test";
  std::cout << "channel n 16: " << whole->pressure_iteration_count << " outer, " << inner_solve_count
            << " inner solves, " << whole->velocity_iteration_count << " inner iterations\n";
  for (const int solve_to_cancel_after : {1, 2, 3, 4, 5, 6, inner_solve_count - 1}) {
    SCOPED_TRACE(solve_to_cancel_after);
    OutputPattern pattern(*run);
    auto [result, report] = SolveCancellingAfterSolve(*run, *parts, solve_to_cancel_after);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().error, ViscosityError::kCancelled);
    EXPECT_EQ(report.solves_started, solve_to_cancel_after) << "an inner solve started after the flag was set";
    EXPECT_EQ(report.solves_finished, solve_to_cancel_after) << "an inner solve ran after the flag was set";
    EXPECT_EQ(parts->outputs.step_try, 0U);
    pattern.ExpectUntouched();
  }
}

// The third outer iteration, as the design's table names it: the flag is set while its candidate's inner solve
// has just finished (inner solve 5), and its direction's solve (6) does not start.
TEST(ViscosityErrors, FlagSetInTheThirdOuterIteration_StopsItsDirectionSolve) {
  const std::unique_ptr<ErrorRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  const std::unique_ptr<CallParts> parts = BuildCallParts(*run);
  OutputPattern pattern(*run);
  auto [result, report] = SolveCancellingAfterSolve(*run, *parts, 5);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().error, ViscosityError::kCancelled);
  EXPECT_EQ(report.solves_started, 5) << "the direction solve started after the flag was set";
  EXPECT_EQ(report.solves_finished, 5);
  EXPECT_EQ(parts->outputs.step_try, 0U);
  pattern.ExpectUntouched();
}

// The flag set between two inner solves of the coupled scene, at the first solve, the second and the last direction
// solve but one: no later inner solve starts, and the four coupled outputs (the blocking faces' velocities, the sealed
// gas pressure, the near faces' w, the free solids' motion) stay as they were too.
TEST(ViscosityErrors, CancelWithCoupling_BetweenInnerSolves_AllOutputsUntouched) {
  const std::unique_ptr<ErrorRun> run = BuildCoupledRun();
  ASSERT_NE(run, nullptr);
  const std::unique_ptr<CallParts> parts = BuildCallParts(*run);
  auto [whole, whole_record] = SolveCancellingAfterSolve(*run, *parts, 0);
  ASSERT_TRUE(whole.has_value()) << static_cast<int>(whole.error().error);
  std::cout << "coupled scene: " << whole->pressure_iteration_count << " outer, " << whole->velocity_solve_count
            << " inner solves, " << whole->velocity_iteration_count << " inner iterations\n";
  const int inner_solve_count = whole->velocity_solve_count;
  ASSERT_GE(inner_solve_count, 3);
  ASSERT_EQ(whole_record.solves_started, inner_solve_count);
  CheckCoupledSpansHoldValues(*run);
  for (const int solve_to_cancel_after : {1, 2, inner_solve_count - 1}) {
    SCOPED_TRACE(solve_to_cancel_after);
    OutputPattern pattern(*run);
    auto [result, report] = SolveCancellingAfterSolve(*run, *parts, solve_to_cancel_after);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().error, ViscosityError::kCancelled);
    EXPECT_EQ(report.solves_started, solve_to_cancel_after) << "an inner solve started after the flag was set";
    EXPECT_EQ(report.solves_finished, solve_to_cancel_after);
    EXPECT_EQ(parts->outputs.step_try, 0U);
    pattern.ExpectUntouched();
  }
}

// ---- The three exclusions, and the lifted inclined solid ----

// The step's capability check reads a summary, not a solve: nothing is written, so there is nothing to keep.
TEST(ViscosityErrors, EachExclusion_IsItsOwnError) {
  struct ExclusionCase {
    ViscositySceneSummary summary{};
    ViscosityError expected = ViscosityError::kNone;
  };
  const std::array<ExclusionCase, 3> cases = {
      ExclusionCase{
          .summary = {.has_viscous_ingredient = true, .has_solid_through_cells = true},
          .expected = ViscosityError::kSolidThroughCellsNotSupported,
      },
      ExclusionCase{
          .summary = {.has_viscous_ingredient = true, .has_size_change_at_surface_solid_or_viscosity_change = true},
          .expected = ViscosityError::kSizeChangeNotSupported,
      },
      ExclusionCase{
          .summary = {.has_viscous_ingredient = true, .has_thin_solid_in_viscous_liquid = true},
          .expected = ViscosityError::kThinSolidNotSupported,
      },
  };
  for (const ExclusionCase& exclusion : cases) {
    const std::expected<void, ViscosityFailure> checked = CheckViscosityCanRun(exclusion.summary);
    ASSERT_FALSE(checked.has_value());
    EXPECT_EQ(checked.error().error, exclusion.expected);
    EXPECT_EQ(checked.error().cell_index.value, grid::kNoIndex);
    EXPECT_EQ(checked.error().face_piece_index.value, grid::kNoIndex);
  }
  // The inclined solid is lifted: its flag alone runs.
  EXPECT_TRUE(CheckViscosityCanRun({.has_viscous_ingredient = true, .has_inclined_solid = true}).has_value());
}

// ---- Buffers: kSolveInBatchesNotSupported and kOutOfMemory ----

TEST(ViscosityErrors, MaxLoadedBlocksAboveZero_IsSolveInBatchesNotSupported) {
  ViscosityBufferSettings settings = BuildTenBlockSettings();
  settings.max_loaded_blocks = 1;
  std::expected<RunMemory, BufferError> block =
      BuildRunMemory(RunOn::kCpu, ComputeViscosityBufferBytes(settings) + 256);
  ASSERT_TRUE(block.has_value());
  const std::expected<ViscosityBuffers, ViscosityFailure> built = BuildViscosityBuffers(settings, *block, *block);
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kSolveInBatchesNotSupported);
  EXPECT_EQ(block->handed_out_bytes(), 0U);
}

TEST(ViscosityErrors, RunMemoryOneByteShort_IsOutOfMemory) {
  const ViscosityBufferSettings settings = BuildTenBlockSettings();
  const std::uint64_t bytes = ComputeViscosityBufferBytes(settings);
  ASSERT_GT(bytes, 1U);
  std::expected<RunMemory, BufferError> block = BuildRunMemory(RunOn::kCpu, static_cast<std::size_t>(bytes - 1));
  ASSERT_TRUE(block.has_value());
  const std::expected<ViscosityBuffers, ViscosityFailure> built = BuildViscosityBuffers(settings, *block, *block);
  ASSERT_FALSE(built.has_value());
  EXPECT_EQ(built.error().error, ViscosityError::kOutOfMemory);
  EXPECT_GT(built.error().magnitude, 0.0);  // The bytes of the piece that did not fit.
  EXPECT_LE(built.error().magnitude, static_cast<double>(bytes));
}

// ---- kInternalFault ----
//
// A state no input produces, reached by changing what the buffers hold. The states in the steps and in the mappings are
// reached in the tests of those headers (listed in the task report): FindRatePointFailureOfKey and FindPassFailureOfKey
// for a key no item holds, ComputeFittedChangeFrom for a position count no list gives, FindFittedFaces for a position
// outside the grid, BuildStretchPointsOfCell for three free solids, BuildViscosityBuffers for an estimate that the
// build does not match, and the failure mappings for a value outside their tables.

TEST(ViscosityErrors, BuffersWithNoOrderBuffers_AreInternalFaultInTheRatePointBuild) {
  const std::unique_ptr<ErrorRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  run->fixture->buffers().arrays().order_buffers.reset();
  const std::unique_ptr<CallParts> parts = BuildCallParts(*run);
  SolveExpectingFailure(*run, *parts, ViscosityError::kInternalFault);
  EXPECT_EQ(run->fixture->buffers().rate_point_step_try(), 0U);
}

TEST(ViscosityErrors, OrderBuffersTooSmallForTheCoefficients_AreInternalFaultInTheRatePointBuild) {
  const std::unique_ptr<ErrorRun> run = BuildChannelRun();
  ASSERT_NE(run, nullptr);
  std::expected<OrderBuffers, BufferError> too_small = BuildOrderBuffers(RunOn::kCpu, 1);
  ASSERT_TRUE(too_small.has_value());
  run->fixture->buffers().arrays().order_buffers = std::move(*too_small);
  const std::unique_ptr<CallParts> parts = BuildCallParts(*run);
  SolveExpectingFailure(*run, *parts, ViscosityError::kInternalFault);
  EXPECT_EQ(run->fixture->buffers().rate_point_step_try(), 0U);
}

// The power lost is the last computation before the outputs: a fault there comes after the whole solve, and the
// outputs are still as they were. Each of the next two tests runs on the channel and on the coupled scene: on the
// coupled scene the coupled outputs (the blocking faces' velocities, the near faces' w, the free solids' motion) are
// written after the power lost would fail, so a write moved before it shows.
TEST(ViscosityErrors, BuffersWithNoSumBuffers_AreInternalFaultAfterTheWholeSolve) {
  for (const auto build_run : {BuildChannelRun, BuildCoupledRun}) {
    const std::unique_ptr<ErrorRun> run = build_run();
    ASSERT_NE(run, nullptr);
    run->fixture->buffers().arrays().sum_buffers.reset();
    const std::unique_ptr<CallParts> parts = BuildCallParts(*run);
    SolveExpectingFailure(*run, *parts, ViscosityError::kInternalFault);
  }
}

TEST(ViscosityErrors, SumBuffersTooSmallForTheBlocks_AreInternalFaultAfterTheWholeSolve) {
  for (const auto build_run : {BuildChannelRun, BuildCoupledRun}) {
    const std::unique_ptr<ErrorRun> run = build_run();
    ASSERT_NE(run, nullptr);
    std::expected<SumBuffers, BufferError> too_small = BuildSumBuffers(RunOn::kCpu, 0);
    ASSERT_TRUE(too_small.has_value());
    run->fixture->buffers().arrays().sum_buffers = std::move(*too_small);
    const std::unique_ptr<CallParts> parts = BuildCallParts(*run);
    SolveExpectingFailure(*run, *parts, ViscosityError::kInternalFault);
  }
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
