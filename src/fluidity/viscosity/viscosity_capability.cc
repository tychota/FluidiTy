#include "fluidity/viscosity/viscosity_capability.h"

#include <expected>

#include "fluidity/viscosity/viscosity_error.h"

namespace fluidity::viscosity {

std::expected<void, ViscosityFailure> CheckViscosityCanRun(const ViscositySceneSummary& scene) {
  // Step 1: without a viscous ingredient no solid, size change or thin solid touches viscous liquid.
  if (!scene.has_viscous_ingredient) {
    return {};
  }
  // Step 2: the first exclusion in the order of ViscosityError. A lift deletes its line.
  if (scene.has_solid_through_cells) {
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kSolidThroughCellsNotSupported});
  }
  if (scene.has_inclined_solid) {
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kInclinedSolidNotSupported});
  }
  if (scene.has_size_change_at_surface_solid_or_viscosity_change) {
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kSizeChangeNotSupported});
  }
  if (scene.has_thin_solid_in_viscous_liquid) {
    return std::unexpected(ViscosityFailure{.error = ViscosityError::kThinSolidNotSupported});
  }
  return {};
}

}  // namespace fluidity::viscosity
