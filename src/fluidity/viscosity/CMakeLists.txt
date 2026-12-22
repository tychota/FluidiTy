fluidity_add_headers(
  deformation_rate.h
  failure_mapping.h
  fitted_change.h
  rate_point_steps.h
  rate_points.h
  viscosity_advice.h
  viscosity_buffers.h
  viscosity_capability.h
  viscosity_error.h
  viscosity_error_message.h
  viscosity_memory_estimate.h
  viscosity_pass_steps.h
  viscosity_passes.h
)

target_sources(
  fluidity
  PRIVATE
    rate_points_cpu.cc
    viscosity_advice.cc
    viscosity_buffers.cc
    viscosity_capability.cc
    viscosity_error_message.cc
    viscosity_memory_estimate.cc
    viscosity_passes_cpu.cc
)

fluidity_add_test(viscosity_failure_mapping_test SOURCES failure_mapping.test.cc LABEL cpu)
fluidity_add_test(viscosity_error_message_test SOURCES viscosity_error_message.test.cc LABEL cpu)
fluidity_add_test(
  viscosity_error_shared_gpu_compile_test
  SOURCES viscosity_error.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(viscosity_deformation_rate_test SOURCES deformation_rate.test.cc LABEL cpu)
fluidity_add_test(
  viscosity_deformation_rate_shared_gpu_compile_test
  SOURCES deformation_rate.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(viscosity_fitted_change_test SOURCES fitted_change.test.cc LABEL cpu)
fluidity_add_test(
  viscosity_fitted_change_shared_gpu_compile_test
  SOURCES fitted_change.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(
  viscosity_rate_point_steps_shared_gpu_compile_test
  SOURCES rate_point_steps.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(
  viscosity_pass_steps_shared_gpu_compile_test
  SOURCES viscosity_pass_steps.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(viscosity_advice_test SOURCES viscosity_advice.test.cc LABEL cpu)
fluidity_add_test(viscosity_capability_test SOURCES viscosity_capability.test.cc LABEL cpu)
fluidity_add_test(viscosity_buffers_test SOURCES viscosity_buffers.test.cc LABEL cpu)
fluidity_add_test(viscosity_memory_estimate_test SOURCES viscosity_memory_estimate.test.cc LABEL cpu)

# Test-only: the references and scenes that the tests of this module share. Never linked by the library.
fluidity_add_test_library(
  fluidity_viscosity_test_support
  SOURCES
  testing/edge_rules_reference.cc
  testing/nearby_face_positions_reference.cc
  testing/rate_point_fixture.cc
  testing/rate_point_sets_reference.cc
  testing/viscosity_scenes.cc
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  viscosity_nearby_face_positions_reference_test
  SOURCES testing/nearby_face_positions_reference.test.cc
  LABEL cpu
  LINKS fluidity_viscosity_test_support
)

fluidity_add_test(
  viscosity_rate_point_sets_reference_test
  SOURCES testing/rate_point_sets_reference.test.cc
  LABEL cpu
  LINKS fluidity_viscosity_test_support
)

fluidity_add_test(
  viscosity_scenes_test
  SOURCES testing/viscosity_scenes.test.cc
  LABEL cpu
  LINKS fluidity_viscosity_test_support
)

fluidity_add_test(
  viscosity_edge_rules_reference_test
  SOURCES testing/edge_rules_reference.test.cc
  LABEL cpu
  LINKS fluidity_viscosity_test_support
)
target_compile_definitions(
  viscosity_edge_rules_reference_test
  PRIVATE
    FLUIDITY_EDGE_RULE_CASES_PATH="${CMAKE_SOURCE_DIR}/tests/viscosity/data/edge_rule_cases.txt"
)

fluidity_add_test(
  viscosity_rate_points_stretch_test
  SOURCES rate_points.stretch.test.cc
  LABEL cpu
  LINKS fluidity_viscosity_test_support
)

fluidity_add_test(
  viscosity_rate_points_shear_test
  SOURCES rate_points.shear.test.cc
  LABEL cpu
  LINKS fluidity_viscosity_test_support
)

fluidity_add_test(
  viscosity_rate_points_fitted_test
  SOURCES rate_points.fitted.test.cc
  LABEL cpu
  LINKS fluidity_viscosity_test_support
)

fluidity_add_test(
  viscosity_passes_test
  SOURCES viscosity_passes.test.cc
  LABEL cpu
  LINKS fluidity_viscosity_test_support
)
