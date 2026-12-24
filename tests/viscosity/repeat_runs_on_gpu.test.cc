// Needs a CUDA GPU: label gpu. Built in the CUDA container, run only on the owner's machine with a GPU.
//
// The repeat run of design 06 section 7 (GPU): two runs of the two-viscosity shear case give the same bytes, and the
// list of the rate points by face lists the same pairs as the list by rate point.
//
// The shear case is the channel of the CPU tests across a size change (n 32, ratio 10: two liquids of 1 and 10 Pa s,
// the plate at 1 m/s, steps of 0.005 s) stepped five times on the GPU. Each run builds its scene, its copies to the GPU
// and its buffers again, so the second run shares nothing with the first but the code. After each step the run keeps
// the words of the pressure and of the velocity; after the last it reads the rate points of the buffers: every field of
// every rate point (the kind, the axes, the cell, the place of its first coefficient, the count, the weight and the
// rate from solids by bits), the coefficients by rate point, the uses by face and the first use of each face. The two
// runs must give the same words in every array and the same iteration counts. The words of the first run go to
// WriteResultDigest, so the two runs of the owner's script (digests-first.txt and digests-second.txt) must agree as
// well.
//
// The list by face is the grouping of the coefficients by the face place they name (a coefficient of a near face names
// a place after the face places, one for each near face). The check builds the pairs (face, rate point, coefficient)
// from the list by rate point and from the list by face, sorts both and demands the same pairs, once each, and that
// every face lists its rate points in ascending order of index. It runs on the shear case and on the springy layer,
// whose near faces are the unknowns after the face places.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "fluidity/base/buffer.h"
#include "fluidity/base/testing/base_support.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/viscosity/deformation_rate.h"
#include "fluidity/viscosity/solve_viscosity_and_pressure.h"
#include "fluidity/viscosity/testing/gpu_scene_run.h"
#include "fluidity/viscosity/testing/rate_point_fixture.h"
#include "fluidity/viscosity/testing/viscosity_scenes.h"
#include "fluidity/viscosity/viscosity_buffers.h"
#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {
namespace {

// NOLINTBEGIN(readability-function-cognitive-complexity): a test expands one branch for each EXPECT_ macro.

using testing::GpuSceneRun;
using testing::RatePointFixture;

constexpr int kRepeatStepCount = 5;

template <typename Value>
std::vector<Value> ReadValues(const Buffer<Value>& buffer, std::size_t count) {
  std::vector<Value> on_cpu(count);
  if (count > 0) {
    EXPECT_TRUE(ReadBuffer<Value>(buffer, std::span<Value>(on_cpu)).has_value());
  }
  return on_cpu;
}

std::uint64_t ToWord(double value) {
  return std::bit_cast<std::uint64_t>(value);
}

void CopyWordsToEnd(std::span<const double> values, std::vector<std::uint64_t>& words) {
  for (const double value : values) {
    words.push_back(ToWord(value));
  }
}

// The rate points and the lists of the last call, read from the GPU buffers.
struct RatePointLists {
  std::vector<DeformationRatePoint> points;
  std::vector<FaceCoefficient> coefficients;
  std::vector<RatePointUse> point_uses;
  std::vector<std::uint32_t> first_use_of_face;
  std::size_t face_place_count = 0;
};

RatePointLists ReadRatePointLists(const ViscosityBuffers& buffers, std::size_t face_place_count) {
  const ViscosityArrays& arrays = buffers.arrays();
  const auto point_count = static_cast<std::size_t>(buffers.rate_point_count());
  const auto coefficient_count = static_cast<std::size_t>(buffers.rate_coefficient_count());
  const auto near_face_count = static_cast<std::size_t>(buffers.material_face_count());
  RatePointLists lists;
  lists.face_place_count = face_place_count;
  lists.points = ReadValues(arrays.points, point_count);
  lists.coefficients = ReadValues(arrays.coefficients, coefficient_count);
  lists.point_uses = ReadValues(arrays.point_uses, coefficient_count);
  lists.first_use_of_face = ReadValues(arrays.first_use_of_face, face_place_count + near_face_count + 1);
  return lists;
}

// Every field of every array as words, in the order of the arrays.
std::vector<std::uint64_t> ToWords(const RatePointLists& lists) {
  std::vector<std::uint64_t> words;
  for (const DeformationRatePoint& point : lists.points) {
    words.push_back(static_cast<std::uint64_t>(point.kind));
    words.push_back(static_cast<std::uint64_t>(point.first_axis));
    words.push_back(static_cast<std::uint64_t>(point.second_axis));
    words.push_back(static_cast<std::uint64_t>(point.cell.value));
    words.push_back(static_cast<std::uint64_t>(point.first_coefficient));
    words.push_back(static_cast<std::uint64_t>(point.coefficient_count));
    words.push_back(ToWord(point.point_weight));
    words.push_back(ToWord(point.rate_from_solids));
  }
  for (const FaceCoefficient& coefficient : lists.coefficients) {
    words.push_back(coefficient.face_piece_index.value);
    words.push_back(ToWord(coefficient.coefficient));
  }
  for (const RatePointUse& use : lists.point_uses) {
    words.push_back(use.point_index);
    words.push_back(ToWord(use.coefficient));
  }
  for (const std::uint32_t first_use : lists.first_use_of_face) {
    words.push_back(first_use);
  }
  return words;
}

// One scene, stepped on the GPU: its steps' counts and the words of everything it wrote.
struct RepeatRun {
  bool is_ok = false;
  std::vector<std::uint64_t> field_words;  // The pressure and the velocity after each step.
  std::vector<std::uint64_t> rate_point_words;  // The rate points and the lists after the last step.
  std::vector<int> iteration_counts;  // Outer, inner solves and inner iterations of each step, in turn.
};

testing::ShearChannelSettings BuildTwoViscosityShearSettings() {
  testing::ShearChannelSettings settings;
  settings.layout = testing::SceneLayout::kSizeChange;
  settings.n = 32;
  settings.ratio = 10.0;
  settings.top_speed = 1.0;
  settings.dt = 0.005;
  settings.profile = [](double height) {
    return height;
  };
  return settings;
}

RepeatRun BuildTwoViscosityShearRun() {
  RepeatRun run;
  const testing::ShearChannelSettings scene_settings = BuildTwoViscosityShearSettings();
  const std::unique_ptr<RatePointFixture> fixture = testing::BuildRatePointFixture(scene_settings);
  EXPECT_NE(fixture, nullptr);
  if (fixture == nullptr) {
    return run;
  }
  // The two liquids of the scene: 1 Pa s below the change and the ratio above, as the CPU tests give them.
  const bool has_two_liquids = testing::ApplyTwoLiquids(*fixture, scene_settings.ratio);
  EXPECT_TRUE(has_two_liquids);
  if (!has_two_liquids) {
    return run;
  }
  const std::unique_ptr<GpuSceneRun> gpu_run = GpuSceneRun::Build(*fixture);
  EXPECT_NE(gpu_run, nullptr);
  if (gpu_run == nullptr) {
    return run;
  }
  const ViscositySettings settings;
  for (int step = 0; step < kRepeatStepCount; ++step) {
    const std::expected<ViscosityResult, ViscosityFailure> result = gpu_run->SolveNextStep(settings);
    EXPECT_TRUE(result.has_value()) << "step " << step << ": error "
                                    << (result.has_value() ? 0 : static_cast<int>(result.error().error));
    if (!result.has_value()) {
      return run;
    }
    run.iteration_counts.push_back(result->pressure_iteration_count);
    run.iteration_counts.push_back(result->velocity_solve_count);
    run.iteration_counts.push_back(result->velocity_iteration_count);
    CopyWordsToEnd(gpu_run->pressure(), run.field_words);
    CopyWordsToEnd(gpu_run->velocity_after_pressure(), run.field_words);
  }
  const std::size_t face_place_count =
      std::size_t{fixture->staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  run.rate_point_words = ToWords(ReadRatePointLists(gpu_run->buffers(), face_place_count));
  run.is_ok = true;
  return run;
}

// Two runs of the two-viscosity shear case, each from a scene built again: the same words in every array.
TEST(RepeatRunOnGpu, TwoViscosityShear_SameBytesInEveryOutput) {
  const RepeatRun first = BuildTwoViscosityShearRun();
  const RepeatRun second = BuildTwoViscosityShearRun();
  ASSERT_TRUE(first.is_ok);
  ASSERT_TRUE(second.is_ok);
  ASSERT_FALSE(first.rate_point_words.empty());
  ASSERT_FALSE(first.field_words.empty());
  EXPECT_EQ(first.iteration_counts, second.iteration_counts);
  EXPECT_EQ(first.rate_point_words.size(), second.rate_point_words.size());
  EXPECT_TRUE(first.rate_point_words == second.rate_point_words) << "the rate points or their lists differ";
  EXPECT_EQ(first.field_words.size(), second.field_words.size());
  EXPECT_TRUE(first.field_words == second.field_words) << "the pressure or the velocity differ";
  std::cout << "two-viscosity shear, " << kRepeatStepCount << " steps: " << first.rate_point_words.size()
            << " rate point words and " << first.field_words.size() << " field words equal in both runs\n";
  WriteResultDigest(
      "Viscosity repeat run, two-viscosity shear, rate points and lists",
      std::span<const std::uint64_t>(first.rate_point_words)
  );
  WriteResultDigest(
      "Viscosity repeat run, two-viscosity shear, pressure and velocity",
      std::span<const std::uint64_t>(first.field_words)
  );
}

// One pair of the lists: the face (a face place, or a place after them for a near face), the rate point and the
// coefficient's bits.
using UsePair = std::array<std::uint64_t, 3>;

// The pairs the list by rate point gives, ascending.
std::vector<UsePair> ToPairsByRatePoint(const RatePointLists& lists) {
  std::vector<UsePair> pairs;
  for (std::size_t point_index = 0; point_index < lists.points.size(); ++point_index) {
    const DeformationRatePoint& point = lists.points[point_index];
    for (std::int32_t entry = 0; entry < point.coefficient_count; ++entry) {
      const auto index = static_cast<std::size_t>(point.first_coefficient) + static_cast<std::size_t>(entry);
      const FaceCoefficient& coefficient = lists.coefficients[index];
      const std::uint32_t named_place = coefficient.face_piece_index.value;
      // A near face's unknown, kFirstMaterialUnknown + m, is the place face_place_count + m of the list by face.
      const std::uint64_t destination = named_place >= kFirstMaterialUnknown
          ? lists.face_place_count + (named_place - kFirstMaterialUnknown)
          : named_place;
      pairs.push_back({destination, point_index, ToWord(coefficient.coefficient)});
    }
  }
  std::ranges::sort(pairs);
  return pairs;
}

// The pairs the list by face gives, ascending, and whether every face lists its rate points in ascending order.
struct PairsByFace {
  std::vector<UsePair> pairs;
  bool is_ascending_in_every_face = true;
};

PairsByFace ToPairsByFace(const RatePointLists& lists) {
  PairsByFace by_face;
  const std::size_t destination_count = lists.first_use_of_face.size() - 1;
  for (std::size_t destination = 0; destination < destination_count; ++destination) {
    const std::uint32_t first_use = lists.first_use_of_face[destination];
    const std::uint32_t end_use = lists.first_use_of_face[destination + 1];
    for (std::uint32_t use = first_use; use < end_use && use < lists.point_uses.size(); ++use) {
      const RatePointUse& point_use = lists.point_uses[use];
      by_face.pairs.push_back({destination, point_use.point_index, ToWord(point_use.coefficient)});
      if (use > first_use && lists.point_uses[use - 1].point_index > point_use.point_index) {
        by_face.is_ascending_in_every_face = false;
      }
    }
  }
  std::ranges::sort(by_face.pairs);
  return by_face;
}

// Steps `fixture`'s scene once on the GPU and checks that the list by face lists the pairs of the list by rate point.
void CheckListByFaceMatchesListByRatePoint(RatePointFixture& fixture, const std::string& name) {
  const std::unique_ptr<GpuSceneRun> gpu_run = GpuSceneRun::Build(fixture);
  ASSERT_NE(gpu_run, nullptr) << name;
  const ViscositySettings settings;
  const std::expected<ViscosityResult, ViscosityFailure> result = gpu_run->SolveNextStep(settings);
  ASSERT_TRUE(result.has_value()) << name << ": error " << static_cast<int>(result.error().error);
  const std::size_t face_place_count =
      std::size_t{fixture.staggered_grid().counts().cell_blocks} * grid::kFacePlacesPerBlock;
  const RatePointLists lists = ReadRatePointLists(gpu_run->buffers(), face_place_count);
  ASSERT_FALSE(lists.points.empty()) << name;
  ASSERT_EQ(lists.first_use_of_face.size(), face_place_count + fixture.scene->material_faces.size() + 1) << name;
  EXPECT_EQ(lists.first_use_of_face.front(), 0U) << name;
  EXPECT_EQ(lists.first_use_of_face.back(), lists.coefficients.size()) << name;
  const std::vector<UsePair> by_rate_point = ToPairsByRatePoint(lists);
  const PairsByFace by_face = ToPairsByFace(lists);
  EXPECT_EQ(by_face.pairs.size(), by_rate_point.size()) << name;
  EXPECT_TRUE(by_face.pairs == by_rate_point) << name << ": the two lists name different pairs";
  EXPECT_TRUE(by_face.is_ascending_in_every_face) << name << ": a face lists its rate points out of order";
  std::cout << name << ": " << lists.points.size() << " rate points, " << by_rate_point.size()
            << " pairs in both lists\n";
}

TEST(RepeatRunOnGpu, ListByFace_ListsTheSamePairsAsTheListByRatePoint) {
  const std::unique_ptr<RatePointFixture> shear = testing::BuildRatePointFixture(BuildTwoViscosityShearSettings());
  ASSERT_NE(shear, nullptr);
  CheckListByFaceMatchesListByRatePoint(*shear, "two-viscosity shear");
  const std::unique_ptr<RatePointFixture> layer =
      testing::BuildRatePointFixture(testing::SpringyLayerSettings{.viscosity = 1.0});
  ASSERT_NE(layer, nullptr);
  ASSERT_FALSE(layer->scene->material_faces.empty());
  CheckListByFaceMatchesListByRatePoint(*layer, "springy layer");
}

// NOLINTEND(readability-function-cognitive-complexity)

}  // namespace
}  // namespace fluidity::viscosity
