# Functional tests of the viscosity module, one file each.

fluidity_add_test(
  nearby_face_positions_functional_test
  SOURCES
  nearby_face_positions.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  fitted_change_reference_functional_test
  SOURCES
  fitted_change_reference.test.cc
  LABEL
  cpu
  TIER
  functional
)
# The cases the exact reference wrote (reference/viscosity/fitted_change.py).
target_compile_definitions(
  fitted_change_reference_functional_test
  PRIVATE
    FLUIDITY_FITTED_CHANGE_CASES_PATH="${CMAKE_CURRENT_SOURCE_DIR}/data/fitted_change_cases.txt"
)

fluidity_add_test(
  viscosity_scenes_functional_test
  SOURCES
  viscosity_scenes.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  rate_point_sets_functional_test
  SOURCES
  rate_point_sets.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  edge_rules_functional_test
  SOURCES
  edge_rules.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)
target_compile_definitions(
  edge_rules_functional_test
  PRIVATE
    FLUIDITY_EDGE_RULE_CASES_PATH="${CMAKE_SOURCE_DIR}/tests/viscosity/data/edge_rule_cases.txt"
)

fluidity_add_test(
  rate_points_stretch_functional_test
  SOURCES
  rate_points_stretch.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  rate_points_shear_functional_test
  SOURCES
  rate_points_shear.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  rate_points_fitted_functional_test
  SOURCES
  rate_points_fitted.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)

fluidity_add_test(
  passes_symmetric_functional_test
  SOURCES
  passes_symmetric.test.cc
  LABEL
  cpu
  TIER
  functional
  LINKS
  fluidity_viscosity_test_support
)
