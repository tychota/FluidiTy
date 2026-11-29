// Test-only: which value of an array a try shows, stated with one flag per particle.
//
// Purpose: give the tests of arrays that a try changes one plain statement of the newest value of every particle,
//   to compare the arrays of the code with.
//
// Idea: an array has the committed value of every particle and, for a particle written in this try, a try value. The
//   newest value of a particle is its try value when it was written and its committed value otherwise. The model keeps
//   one flag per particle and nothing else: no buffer to read from or write to, no run of blocks. Committing is
//   possible when no particle of the array was written, or when every one was.
//   Example: 6 committed values, particles 0..2 written, then 2..4: the newest value of particles 0 and 1 is the first
//   write, of 2 to 4 the second write (2 was overwritten), and of 5 the committed value. Particle 5 has no flag, so
//   the array cannot be committed yet.
//
// Words:
//   newest value  the try value of a particle written in this try, otherwise its committed value
// Owns:    NewestValuesModel, ApplyWrite, ComputeNewest, ComputeCanCommit, ApplyCommit
// Uses:    nothing outside the standard library
// Used by: the tests of the arrays that a try changes in the particles module, never the library itself
// Read:    docs/method-paper/fluidity-method.typ <sec-particles>

#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace fluidity::particles {

// The values of one array of one material, one entry per particle in each vector.
template <typename T>
struct NewestValuesModel {
  std::vector<T> committed;
  std::vector<T> in_try;  // Meaningful only where is_written is 1.
  std::vector<std::uint8_t> is_written;  // 1: the particle was written in this try.
};

// Writes `values` for the particles first_particle, first_particle + 1, ...: the try value and the flag of each.
// A particle written twice keeps the last value.
// Requires: the three vectors have the same size; first_particle + values.size() is at most the number of particles.
template <typename T>
void ApplyWrite(NewestValuesModel<T>& model, std::size_t first_particle, std::span<const T> values) {
  assert(model.in_try.size() == model.committed.size());
  assert(model.is_written.size() == model.committed.size());
  assert(first_particle + values.size() <= model.committed.size());
  for (std::size_t offset = 0; offset < values.size(); ++offset) {
    model.in_try[first_particle + offset] = values[offset];
    model.is_written[first_particle + offset] = 1;
  }
}

// Gives the newest value of one particle: its try value when it was written, its committed value otherwise.
// Requires: the three vectors have the same size; `particle` is below the number of particles.
template <typename T>
T ComputeNewest(const NewestValuesModel<T>& model, std::size_t particle) {
  assert(model.in_try.size() == model.committed.size());
  assert(model.is_written.size() == model.committed.size());
  assert(particle < model.committed.size());
  return model.is_written[particle] != 0 ? model.in_try[particle] : model.committed[particle];
}

// Tells whether the array may be committed: no particle was written, or every particle was.
template <typename T>
bool ComputeCanCommit(const NewestValuesModel<T>& model) {
  const bool has_written = std::ranges::any_of(model.is_written, [](std::uint8_t flag) {
    return flag != 0;
  });
  const bool has_unwritten = std::ranges::any_of(model.is_written, [](std::uint8_t flag) {
    return flag == 0;
  });
  return !(has_written && has_unwritten);
}

// Makes the newest value of every particle its committed value and clears every flag.
// Requires: ComputeCanCommit(model).
template <typename T>
void ApplyCommit(NewestValuesModel<T>& model) {
  assert(ComputeCanCommit(model));
  for (std::size_t particle = 0; particle < model.committed.size(); ++particle) {
    model.committed[particle] = ComputeNewest(model, particle);
    model.is_written[particle] = 0;
  }
}

}  // namespace fluidity::particles
