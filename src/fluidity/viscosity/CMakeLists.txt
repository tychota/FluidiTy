fluidity_add_headers(
  deformation_rate.h
  failure_mapping.h
  fitted_change.h
  pressure_failure_mapping.h
  rate_point_build_steps.h
  rate_point_steps.h
  rate_points.h
  rate_points_gpu.h
  solve_viscosity_and_pressure.h
  solve_viscosity_and_pressure_gpu.h
  solve_viscosity_and_pressure_loop.h
  solve_viscosity_and_pressure_steps.h
  velocity_solve.h
  velocity_solve_device_steps.h
  velocity_solve_gpu.h
  velocity_solve_loop.h
  velocity_solve_steps.h
  viscosity_advice.h
  viscosity_buffers.h
  viscosity_capability.h
  viscosity_error.h
  viscosity_error_message.h
  viscosity_memory_estimate.h
  viscosity_pass_call.h
  viscosity_pass_steps.h
  viscosity_passes.h
  viscosity_passes_gpu.h
  viscosity_stack_gpu.h
  viscosity_status_record.h
  viscous_push.h
  viscous_push_gpu.h
  viscous_push_steps.h
  viscous_solid_types.h
)

target_sources(
  fluidity
  PRIVATE
    rate_points_cpu.cc
    solve_viscosity_and_pressure_cpu.cc
    velocity_solve_cpu.cc
    viscosity_advice.cc
    viscosity_buffers.cc
    viscosity_capability.cc
    viscosity_error_message.cc
    viscosity_memory_estimate.cc
    viscosity_passes_cpu.cc
    viscous_push_cpu.cc
)
fluidity_add_gpu_sources(
  rate_points_gpu.cu
  solve_viscosity_and_pressure_gpu.cu
  velocity_solve_gpu.cu
  viscosity_passes_gpu.cu
  viscosity_stack_gpu.cu
  viscous_push_gpu.cu
)
# ptxas prints the stack frame and the spills of each GPU function for each architecture, so every compile of the file
# with CUDA shows the stack the GPU functions keep against the driver's default (rate_points_gpu.h,
# viscosity_passes_gpu.h). Source properties are seen only in the folder that made the target, so the line names the
# library's folder.
set_source_files_properties(
  rate_points_gpu.cu
  solve_viscosity_and_pressure_gpu.cu
  velocity_solve_gpu.cu
  viscosity_passes_gpu.cu
  viscous_push_gpu.cu
  TARGET_DIRECTORY fluidity
  PROPERTIES COMPILE_OPTIONS "-Xptxas=-v"
)

fluidity_add_test(viscosity_failure_mapping_test SOURCES failure_mapping.test.cc LABEL cpu)
fluidity_add_test(
  viscosity_pressure_failure_mapping_test
  SOURCES pressure_failure_mapping.test.cc
  LABEL cpu
)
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
fluidity_add_test(
  viscosity_velocity_solve_steps_shared_gpu_compile_test
  SOURCES velocity_solve_steps.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(
  viscosity_velocity_solve_device_steps_shared_gpu_compile_test
  SOURCES velocity_solve_device_steps.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(
  viscosity_solve_viscosity_and_pressure_steps_shared_gpu_compile_test
  SOURCES solve_viscosity_and_pressure_steps.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(viscosity_rate_point_build_steps_test SOURCES rate_point_build_steps.test.cc LABEL cpu)
fluidity_add_test(
  viscosity_rate_point_build_steps_shared_gpu_compile_test
  SOURCES rate_point_build_steps.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(
  viscosity_rate_points_no_gpu_test
  SOURCES rate_points.no_gpu.test.cc
  LABEL no_gpu
  LINKS fluidity_viscosity_test_support
)
fluidity_add_test(
  viscosity_passes_no_gpu_test
  SOURCES viscosity_passes.no_gpu.test.cc
  LABEL no_gpu
  LINKS fluidity_viscosity_test_support
)
fluidity_add_test(
  viscosity_memory_estimate_no_gpu_test
  SOURCES viscosity_memory_estimate.no_gpu.test.cc
  LABEL no_gpu
)
fluidity_add_test(
  viscosity_velocity_solve_no_gpu_test
  SOURCES velocity_solve.no_gpu.test.cc
  LABEL no_gpu
  LINKS fluidity_viscosity_test_support
)
fluidity_add_test(
  viscosity_solve_viscosity_and_pressure_no_gpu_test
  SOURCES solve_viscosity_and_pressure.no_gpu.test.cc
  LABEL no_gpu
  LINKS fluidity_viscosity_test_support
)
fluidity_add_test(viscosity_status_record_test SOURCES viscosity_status_record.test.cc LABEL cpu)
fluidity_add_test(
  viscosity_status_record_shared_gpu_compile_test
  SOURCES viscosity_status_record.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(viscosity_viscous_solid_types_test SOURCES viscous_solid_types.test.cc LABEL cpu)
fluidity_add_test(
  viscosity_viscous_solid_types_shared_gpu_compile_test
  SOURCES viscous_solid_types.shared.gpu_compile.test.cu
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
  testing/coupled_terms_reference.cc
  testing/edge_rules_reference.cc
  testing/gpu_rate_point_mirror.cc
  testing/gpu_scene_run.cc
  testing/nearby_face_positions_reference.cc
  testing/rate_point_fixture.cc
  testing/rate_point_sets_reference.cc
  testing/steps_of_scene.cc
  testing/viscosity_scenes.cc
  LINKS
  fluidity_pressure_test_support
)

fluidity_add_test(
  viscosity_coupled_terms_reference_test
  SOURCES testing/coupled_terms_reference.test.cc
  LABEL cpu
  LINKS fluidity_viscosity_test_support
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
  viscosity_read_values_test
  SOURCES testing/read_values.test.cc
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
  viscosity_rate_points_solids_test
  SOURCES rate_points.solids.test.cc
  LABEL cpu
  LINKS fluidity_viscosity_test_support
)

fluidity_add_test(
  viscosity_viscous_push_steps_shared_gpu_compile_test
  SOURCES viscous_push_steps.shared.gpu_compile.test.cu
  LABEL no_gpu
)

fluidity_add_test(
  viscosity_viscous_push_test
  SOURCES viscous_push.test.cc
  LABEL cpu
  LINKS fluidity_viscosity_test_support
)

fluidity_add_test(
  viscosity_passes_test
  SOURCES viscosity_passes.test.cc
  LABEL cpu
  LINKS fluidity_viscosity_test_support
)

fluidity_add_test(
  viscosity_velocity_solve_test
  SOURCES velocity_solve.test.cc
  LABEL cpu
  LINKS fluidity_viscosity_test_support
)

fluidity_add_test(
  viscosity_velocity_solve_solids_test
  SOURCES velocity_solve.solids.test.cc
  LABEL cpu
  LINKS fluidity_viscosity_test_support
)

fluidity_add_test(
  viscosity_solve_viscosity_and_pressure_test
  SOURCES solve_viscosity_and_pressure.test.cc
  LABEL cpu
  LINKS fluidity_viscosity_test_support
)

fluidity_add_test(
  viscosity_solve_viscosity_and_pressure_solids_test
  SOURCES solve_viscosity_and_pressure.solids.test.cc
  LABEL cpu
  LINKS fluidity_viscosity_test_support
)

fluidity_add_test(
  viscosity_solve_viscosity_and_pressure_coupled_test
  SOURCES solve_viscosity_and_pressure.coupled.test.cc
  LABEL cpu
  LINKS fluidity_viscosity_test_support
)
