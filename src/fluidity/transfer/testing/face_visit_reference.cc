#include "fluidity/transfer/testing/face_visit_reference.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "fluidity/base/axis.h"
#include "fluidity/base/vec3.h"
#include "fluidity/contact/solid_shapes.h"
#include "fluidity/grid/grid_error.h"
#include "fluidity/grid/grid_ids.h"
#include "fluidity/grid/grid_tables.h"
#include "fluidity/grid/nearby_face_weights.h"

namespace fluidity::transfer {
namespace {

// One particle that reaches the face, before the arrays of FaceVisit are filled from the sorted entries.
struct VisitEntry {
  std::uint64_t id;
  double contribution;
  std::uint8_t is_same_side;
  std::uint32_t source_block;
  std::size_t material_index;
  std::uint32_t cell_place;
};

// The position of `face` in `list`, or -1 when the list does not hold it. A list is in ascending face order.
int FindFaceInList(const grid::NearbyFaceList& list, grid::FacePlaceIndex face) {
  for (int position = 0; position < list.count; ++position) {
    if (list.faces[position].value == face.value) {
      return position;
    }
  }
  return -1;
}

// Makes the mask of the faces of `list` that are on the side of a particle: bit i is set when face i is outside every
// solid and carries `particle_side`. A face inside a solid carries {0, kNoPlate}, which a particle with no plate side
// would match, so the outside test comes first. Empty arrays of `face_sides` read as no solid and no plate side.
grid::NearbyFaceMask
BuildSideMask(const grid::NearbyFaceList& list, const FaceSidesAtPlaces& face_sides, contact::PlateSide particle_side) {
  grid::NearbyFaceMask mask{};
  for (int position = 0; position < list.count; ++position) {
    const std::uint32_t face_place = list.faces[position].value;
    const bool is_outside_solid = face_sides.outside_solid.empty() || face_sides.outside_solid[face_place] != 0;
    const contact::PlateSide face_side = face_sides.side.empty() ? contact::PlateSide{} : face_sides.side[face_place];
    if (is_outside_solid && face_side == particle_side) {
      mask.bits[position / 64] |= std::uint64_t{1} << static_cast<unsigned>(position % 64);
    }
  }
  return mask;
}

bool ComputeIsBitSet(const grid::NearbyFaceMask& mask, int position_in_list) {
  return ((mask.bits[position_in_list / 64] >> static_cast<unsigned>(position_in_list % 64)) & 1U) != 0;
}

FaceVisit ToFaceVisit(const std::vector<VisitEntry>& entries) {
  FaceVisit visit;
  for (const VisitEntry& entry : entries) {
    visit.id.push_back(entry.id);
    visit.contribution.push_back(entry.contribution);
    visit.is_same_side.push_back(entry.is_same_side);
    visit.source_block.push_back(entry.source_block);
    visit.material_index.push_back(entry.material_index);
    visit.cell_place.push_back(entry.cell_place);
  }
  return visit;
}

// The indexes of the entries of `visit`, sorted by `before`.
template <typename Before>
std::vector<std::size_t> BuildSortedEntries(const FaceVisit& visit, const Before& before) {
  std::vector<std::size_t> order;
  order.reserve(visit.id.size());
  for (std::size_t entry = 0; entry < visit.id.size(); ++entry) {
    order.push_back(entry);
  }
  std::ranges::sort(order, before);
  return order;
}

// Adds `values` in order, starting at zero.
double ComputeSumOfValues(const std::vector<double>& values) {
  double sum = 0.0;
  for (const double value : values) {
    sum += value;
  }
  return sum;
}

// A running sum for each run of `order`, a run being the entries that follow each other with equal `run_key`; each run
// starts at zero. Gives the run sums in order.
template <typename RunKey>
std::vector<double>
ComputeRunSums(const FaceVisit& visit, const std::vector<std::size_t>& order, const RunKey& run_key) {
  std::vector<double> run_sums;
  for (std::size_t position = 0; position < order.size(); ++position) {
    const std::size_t entry = order[position];
    const bool starts_run = position == 0 || run_key(entry) != run_key(order[position - 1]);
    if (starts_run) {
      run_sums.push_back(0.0);
    }
    run_sums.back() += visit.contribution[entry];
  }
  return run_sums;
}

double ComputeSumOfBlockSums(const FaceVisit& visit, const std::vector<std::size_t>& order) {
  return ComputeSumOfValues(ComputeRunSums(visit, order, [&visit](std::size_t entry) {
    return visit.source_block[entry];
  }));
}

double ComputeSumOfMaterialPartials(const FaceVisit& visit) {
  const std::vector<std::size_t> order = BuildSortedEntries(visit, [&visit](std::size_t first, std::size_t second) {
    return std::tie(visit.source_block[first], visit.material_index[first], visit.cell_place[first], visit.id[first])
        < std::tie(
               visit.source_block[second],
               visit.material_index[second],
               visit.cell_place[second],
               visit.id[second]
        );
  });
  std::vector<double> block_sums;
  double block_sum = 0.0;
  double material_sum = 0.0;
  for (std::size_t position = 0; position < order.size(); ++position) {
    const std::size_t entry = order[position];
    if (position > 0) {
      const std::size_t previous = order[position - 1];
      if (visit.source_block[entry] != visit.source_block[previous]) {
        block_sum += material_sum;
        block_sums.push_back(block_sum);
        block_sum = 0.0;
        material_sum = 0.0;
      } else if (visit.material_index[entry] != visit.material_index[previous]) {
        block_sum += material_sum;
        material_sum = 0.0;
      }
    }
    material_sum += visit.contribution[entry];
  }
  if (!order.empty()) {
    block_sum += material_sum;
    block_sums.push_back(block_sum);
  }
  return ComputeSumOfValues(block_sums);
}

std::string BuildEntryWords(const FaceVisit& visit, std::size_t entry) {
  return "(block " + std::to_string(visit.source_block[entry]) + ", material "
      + std::to_string(visit.material_index[entry]) + ", cell place " + std::to_string(visit.cell_place[entry]) + ")";
}

}  // namespace

FaceVisit BuildFaceVisitReference(
    const grid::GridTables& tables,
    std::span<const ReferenceParticle> counted_particles,
    grid::FacePlaceIndex face,
    const FaceSidesAtPlaces& face_sides
) {
  const Axis axis = grid::ToAxis(face);
  std::vector<VisitEntry> entries;
  for (const ReferenceParticle& particle : counted_particles) {
    grid::GridError error = grid::GridError::kNone;
    const grid::NearbyFaceList list =
        grid::FindNearbyFaces(tables, particle.position, axis, {.value = grid::kNoIndex}, &error);
    if (error != grid::GridError::kNone) {
      ADD_FAILURE() << "particle " << particle.id << " has no list of nearby faces (a position outside every cell)";
      return {};
    }
    const int position_in_list = FindFaceInList(list, face);
    if (position_in_list < 0) {
      continue;
    }
    // The particle is visited when the face has weight above 0 with every listed face kept: that says it reaches it.
    const grid::NearbyFaceWeights weights_of_all_faces =
        grid::ComputeNearbyFaceWeights(tables, list, particle.position, grid::ToMaskOfAll(list));
    const double weight_of_all_faces = grid::ComputeFaceWeight(tables, weights_of_all_faces, position_in_list).weight;
    if (!(weight_of_all_faces > 0.0)) {
      continue;
    }
    // It adds only when the face is on its side, with its weight normalised over its same-side faces.
    const grid::NearbyFaceMask same_side_mask = BuildSideMask(list, face_sides, particle.plate_side);
    const bool is_same_side = ComputeIsBitSet(same_side_mask, position_in_list);
    double same_side_weight = 0.0;
    if (is_same_side) {
      const grid::NearbyFaceWeights weights_of_same_side_faces =
          grid::ComputeNearbyFaceWeights(tables, list, particle.position, same_side_mask);
      same_side_weight = grid::ComputeFaceWeight(tables, weights_of_same_side_faces, position_in_list).weight;
    }
    entries.push_back({
        .id = particle.id,
        .contribution = is_same_side ? (particle.mass * same_side_weight) * particle.velocity_term : 0.0,
        .is_same_side = static_cast<std::uint8_t>(is_same_side ? 1 : 0),
        .source_block = grid::ToCellBlockIndex(list.cell).value,
        .material_index = particle.material_index,
        .cell_place = list.cell.value,
    });
  }
  std::ranges::sort(entries, [](const VisitEntry& first, const VisitEntry& second) {
    return std::tie(first.source_block, first.material_index, first.cell_place, first.id)
        < std::tie(second.source_block, second.material_index, second.cell_place, second.id);
  });
  return ToFaceVisit(entries);
}

double ComputeOrderedSumReference(const FaceVisit& visit) {
  std::vector<double> block_sums;
  for (std::size_t entry = 0; entry < visit.id.size(); ++entry) {
    const bool starts_block = entry == 0 || visit.source_block[entry] != visit.source_block[entry - 1];
    if (starts_block) {
      block_sums.push_back(0.0);
    }
    block_sums.back() += visit.contribution[entry];
  }
  return ComputeSumOfValues(block_sums);
}

std::string FindFirstFaceVisitDifference(const FaceVisit& expected, std::span<const std::uint64_t> actual_ids) {
  const auto is_actual = [actual_ids](std::uint64_t id) {
    return std::ranges::find(actual_ids, id) != actual_ids.end();
  };
  for (std::size_t position = 0; position < expected.id.size(); ++position) {
    if (!is_actual(expected.id[position])) {
      return "missing id " + std::to_string(expected.id[position]) + ": it reaches the face "
          + BuildEntryWords(expected, position) + " but the visit lacks it";
    }
  }
  for (const std::uint64_t id : actual_ids) {
    if (std::ranges::find(expected.id, id) == expected.id.end()) {
      return "extra id " + std::to_string(id) + ": the visit has it but it does not reach the face, or its material is "
                                                "not counted";
    }
  }
  for (std::size_t position = 0; position < actual_ids.size(); ++position) {
    const std::span<const std::uint64_t> earlier_ids = actual_ids.first(position);
    if (std::ranges::find(earlier_ids, actual_ids[position]) != earlier_ids.end()) {
      return "repeated id " + std::to_string(actual_ids[position]) + " at position " + std::to_string(position);
    }
  }
  for (std::size_t position = 0; position < actual_ids.size(); ++position) {
    if (actual_ids[position] != expected.id[position]) {
      return "order differs at position " + std::to_string(position) + ": the visit has id "
          + std::to_string(actual_ids[position]) + " where the rule puts id " + std::to_string(expected.id[position])
          + " " + BuildEntryWords(expected, position);
    }
  }
  return {};
}

double ComputeSumInOrder(const FaceVisit& visit, SumOrder sum_order) {
  const auto block = [&visit](std::size_t entry) {
    return visit.source_block[entry];
  };
  const auto material = [&visit](std::size_t entry) {
    return visit.material_index[entry];
  };
  const auto place = [&visit](std::size_t entry) {
    return visit.cell_place[entry];
  };
  const auto id = [&visit](std::size_t entry) {
    return visit.id[entry];
  };
  switch (sum_order) {
    case SumOrder::kMaterialThenGrouped:
      return ComputeSumOfBlockSums(visit, BuildSortedEntries(visit, [&](std::size_t first, std::size_t second) {
                                     return std::make_tuple(block(first), material(first), place(first), id(first))
                                         < std::make_tuple(block(second), material(second), place(second), id(second));
                                   }));
    case SumOrder::kCellMajorInBlock:
      return ComputeSumOfBlockSums(visit, BuildSortedEntries(visit, [&](std::size_t first, std::size_t second) {
                                     return std::make_tuple(block(first), place(first), material(first), id(first))
                                         < std::make_tuple(block(second), place(second), material(second), id(second));
                                   }));
    case SumOrder::kMaterialMajorAcrossFace: {
      const std::vector<std::size_t> order = BuildSortedEntries(visit, [&](std::size_t first, std::size_t second) {
        return std::make_tuple(material(first), block(first), place(first), id(first))
            < std::make_tuple(material(second), block(second), place(second), id(second));
      });
      return ComputeSumOfValues(ComputeRunSums(visit, order, material));
    }
    case SumOrder::kMergedIdInsideOneMaterial:
      return ComputeSumOfBlockSums(visit, BuildSortedEntries(visit, [&](std::size_t first, std::size_t second) {
                                     return std::make_tuple(block(first), material(first), id(first))
                                         < std::make_tuple(block(second), material(second), id(second));
                                   }));
    case SumOrder::kOnePartialPerBlockAndMaterial:
      return ComputeSumOfMaterialPartials(visit);
    case SumOrder::kOneRunningSumAcrossBlocks: {
      const std::vector<std::size_t> order = BuildSortedEntries(visit, [&](std::size_t first, std::size_t second) {
        return std::make_tuple(block(first), material(first), place(first), id(first))
            < std::make_tuple(block(second), material(second), place(second), id(second));
      });
      double sum = 0.0;
      for (const std::size_t entry : order) {
        sum += visit.contribution[entry];
      }
      return sum;
    }
  }
  return 0.0;
}

}  // namespace fluidity::transfer
