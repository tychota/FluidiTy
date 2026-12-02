fluidity_add_headers(
  cells_from_particles.h
  cells_from_particles_gpu.h
  cells_from_particles_steps.h
  face_sums.h
  face_value_types.h
  failure_mapping.h
  fill_face.h
  filled_velocity.h
  grid_at_particle.h
  grid_from_particles.h
  grid_snapshot.h
  grid_snapshot_gpu.h
  grid_snapshot_steps.h
  grid_to_particles.h
  grid_to_particles_gpu.h
  grid_to_particles_steps.h
  linear_fit.h
  material_set.h
  mix_particle_velocity.h
  on_processor_views.h
  particle_input_check.h
  particles_to_grid.h
  particles_to_grid_gpu.h
  particles_to_grid_steps.h
  same_side_weights.h
  solids_at_faces.h
  transfer_arrays.h
  transfer_buffers.h
  transfer_memory_estimate.h
  transfer_error.h
  transfer_message.h
  transfer_settings.h
  transfer_stage_checks.h
  transfer_stage_gpu.cuh
  transfer_status_record.h
  velocity_fit.h
)

target_sources(
  fluidity
  PRIVATE cells_from_particles_cpu.cc grid_snapshot_cpu.cc grid_to_particles_cpu.cc material_set.cc particles_to_grid_cpu.cc transfer_arrays_cpu.cc transfer_buffers_cpu.cc transfer_memory_estimate.cc transfer_message.cc
)
fluidity_add_gpu_sources(
  cells_from_particles_gpu.cu grid_snapshot_gpu.cu grid_to_particles_gpu.cu particles_to_grid_gpu.cu
)
# ptxas prints the stack frame and the spills of each GPU function for each architecture, so every compile of the file
# with CUDA shows the stack each pass keeps against the driver's default (cells_from_particles_gpu.h,
# grid_to_particles_gpu.h, particles_to_grid_gpu.h, grid_snapshot_gpu.h).
# Source properties are seen only in the folder that made the target, so the line names the library's folder.
set_source_files_properties(
  cells_from_particles_gpu.cu
  grid_snapshot_gpu.cu
  grid_to_particles_gpu.cu
  particles_to_grid_gpu.cu
  TARGET_DIRECTORY fluidity
  PROPERTIES COMPILE_OPTIONS "-Xptxas=-v"
)

fluidity_add_test(
  face_sums_shared_gpu_compile_test
  SOURCES face_sums.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(failure_mapping_test SOURCES failure_mapping.test.cc LABEL cpu)
fluidity_add_test(
  fill_face_shared_gpu_compile_test
  SOURCES fill_face.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(linear_fit_test SOURCES linear_fit.test.cc LABEL cpu)
fluidity_add_test(
  linear_fit_shared_gpu_compile_test
  SOURCES linear_fit.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(material_set_test SOURCES material_set.test.cc LABEL cpu)
fluidity_add_test(mix_particle_velocity_test SOURCES mix_particle_velocity.test.cc LABEL cpu)
fluidity_add_test(
  mix_particle_velocity_shared_gpu_compile_test
  SOURCES mix_particle_velocity.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(
  on_processor_views_shared_gpu_compile_test
  SOURCES on_processor_views.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(particle_input_check_test SOURCES particle_input_check.test.cc LABEL cpu)
fluidity_add_test(
  particle_input_check_shared_gpu_compile_test
  SOURCES particle_input_check.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(
  same_side_weights_shared_gpu_compile_test
  SOURCES same_side_weights.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(transfer_arrays_test SOURCES transfer_arrays.test.cc LABEL cpu)
fluidity_add_test(transfer_arrays_no_gpu_test SOURCES transfer_arrays.no_gpu.test.cc LABEL no_gpu)
fluidity_add_test(transfer_buffers_test SOURCES transfer_buffers.test.cc LABEL cpu)
fluidity_add_test(transfer_memory_estimate_test SOURCES transfer_memory_estimate.test.cc LABEL cpu)
fluidity_add_test(transfer_settings_test SOURCES transfer_settings.test.cc LABEL cpu)
fluidity_add_test(transfer_error_shared_gpu_compile_test SOURCES transfer_error.shared.gpu_compile.test.cu LABEL no_gpu)
fluidity_add_test(transfer_message_test SOURCES transfer_message.test.cc LABEL cpu)
fluidity_add_test(
  transfer_status_record_shared_gpu_compile_test
  SOURCES transfer_status_record.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(velocity_fit_test SOURCES velocity_fit.test.cc LABEL cpu)

# Test-only: the grids, solids, particles and arrays that the tests of this module share. Never linked by the library.
fluidity_add_test_library(
  fluidity_transfer_test_support
  SOURCES
  testing/face_visit_reference.cc
  testing/fill_sources_reference.cc
  testing/grid_snapshot_cases.cc
  testing/grid_to_particles_cases.cc
  testing/transfer_scenes.cc
  LINKS
  fluidity_particles_test_support
  fluidity_grid_testing
  fluidity_base_testing
)
fluidity_add_test(
  fill_sources_reference_test SOURCES testing/fill_sources_reference.test.cc LABEL cpu LINKS fluidity_transfer_test_support
)
fluidity_add_test(
  transfer_scenes_test SOURCES testing/transfer_scenes.test.cc LABEL cpu LINKS fluidity_transfer_test_support
)
fluidity_add_test(
  same_side_weights_test SOURCES same_side_weights.test.cc LABEL cpu LINKS fluidity_transfer_test_support
)
fluidity_add_test(
  face_visit_reference_test SOURCES testing/face_visit_reference.test.cc LABEL cpu LINKS fluidity_transfer_test_support
)
fluidity_add_test(face_sums_test SOURCES face_sums.test.cc LABEL cpu LINKS fluidity_transfer_test_support)
fluidity_add_test(
  particles_to_grid_test SOURCES particles_to_grid.test.cc LABEL cpu LINKS fluidity_transfer_test_support
)
fluidity_add_test(
  grid_snapshot_test SOURCES grid_snapshot.test.cc LABEL cpu LINKS fluidity_transfer_test_support
)
fluidity_add_test(
  grid_to_particles_test SOURCES grid_to_particles.test.cc LABEL cpu LINKS fluidity_transfer_test_support
)
fluidity_add_test(
  grid_at_particle_shared_gpu_compile_test
  SOURCES grid_at_particle.shared.gpu_compile.test.cu
  LABEL no_gpu
)
fluidity_add_test(
  particles_to_grid_no_gpu_test SOURCES particles_to_grid.no_gpu.test.cc LABEL no_gpu LINKS fluidity_transfer_test_support
)
fluidity_add_test(
  grid_snapshot_no_gpu_test SOURCES grid_snapshot.no_gpu.test.cc LABEL no_gpu LINKS fluidity_transfer_test_support
)
fluidity_add_test(
  cells_from_particles_test SOURCES cells_from_particles.test.cc LABEL cpu LINKS fluidity_transfer_test_support
)
fluidity_add_test(
  cells_from_particles_no_gpu_test SOURCES cells_from_particles.no_gpu.test.cc LABEL no_gpu LINKS fluidity_transfer_test_support
)
fluidity_add_test(
  grid_to_particles_no_gpu_test SOURCES grid_to_particles.no_gpu.test.cc LABEL no_gpu LINKS fluidity_transfer_test_support
)
