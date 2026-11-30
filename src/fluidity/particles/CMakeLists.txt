fluidity_add_headers(
  add_particles.h
  adjust_particle_count.h
  adjust_particle_count_gpu.h
  adjust_particle_count_steps.h
  check_particles_gpu.h
  compute_amounts_gpu.h
  group_particles_by_block.h
  group_particles_by_block_gpu.h
  group_particles_by_block_steps.h
  material_arrays.h
  particle_checks_steps.h
  particle_fields.h
  particle_groups.h
  particle_memory_estimate.h
  particles.h
  particles_error.h
  particles_error_message.h
  particles_snapshot.h
  particles_storage.h
  particles_try.h
  remove_particles.h
  remove_particles_gpu.h
  remove_particles_steps.h
  split_and_merge_math.h
)

target_sources(
  fluidity
  PRIVATE
    add_particles_cpu.cc
    adjust_particle_count_cpu.cc
    check_particles_cpu.cc
    compute_amounts_cpu.cc
    group_particles_by_block_cpu.cc
    particle_groups_cpu.cc
    particle_memory_estimate.cc
    particles_cpu.cc
    particles_error_message.cc
    particles_snapshot_cpu.cc
    particles_try_cpu.cc
    remove_particles_cpu.cc
)
fluidity_add_gpu_sources(remove_particles_gpu.cu)

fluidity_add_gpu_sources(
  adjust_particle_count_gpu.cu check_particles_gpu.cu compute_amounts_gpu.cu group_particles_by_block_gpu.cu
)
# ptxas prints the stack frame and the spills of each GPU function for each architecture, so every compile of the file
# with CUDA shows the stack the count rule keeps against the driver's default (adjust_particle_count_gpu.h).
# Source properties are seen only in the folder that made the target, so the line names the library's folder.
set_source_files_properties(adjust_particle_count_gpu.cu TARGET_DIRECTORY fluidity PROPERTIES COMPILE_OPTIONS "-Xptxas=-v")

fluidity_add_test(
  add_particles_test SOURCES add_particles.test.cc LABEL cpu LINKS fluidity_particles_test_support
)
fluidity_add_test(
  adjust_particle_count_test
  SOURCES adjust_particle_count.test.cc
  LABEL cpu
  LINKS fluidity_particles_test_support
)
fluidity_add_test(
  adjust_particle_count_steps_test
  SOURCES adjust_particle_count_steps.test.cc
  LABEL cpu
  LINKS fluidity_particles_test_support
)
fluidity_add_test(
  group_particles_by_block_test
  SOURCES group_particles_by_block.test.cc
  LABEL cpu
  LINKS fluidity_particles_test_support
)
fluidity_add_test(
  particles_try_test SOURCES particles_try.test.cc LABEL cpu LINKS fluidity_particles_test_support
)

fluidity_add_test(particle_checks_steps_test SOURCES particle_checks_steps.test.cc LABEL cpu LINKS fluidity_grid_testing)

fluidity_add_test(
  remove_particles_test SOURCES remove_particles.test.cc LABEL cpu LINKS fluidity_particles_test_support
)
fluidity_add_test(
  remove_particles_steps_test SOURCES remove_particles_steps.test.cc LABEL cpu LINKS fluidity_particles_test_support
)

fluidity_add_test(particle_fields_test SOURCES particle_fields.test.cc LABEL cpu)
fluidity_add_test(
  particle_groups_test SOURCES particle_groups.test.cc LABEL cpu LINKS fluidity_particles_test_support
)
fluidity_add_test(particles_error_test SOURCES particles_error.test.cc LABEL cpu)
fluidity_add_test(particles_shared_gpu_compile_test SOURCES particles.shared.gpu_compile.test.cu LABEL no_gpu)
fluidity_add_test(split_and_merge_math_test SOURCES split_and_merge_math.test.cc LABEL cpu)

# Test-only: the test grids, materials and named sets of particles that the tests of this module share. Never linked by
# the library.
fluidity_add_test_library(
  fluidity_particles_test_support
  SOURCES
  testing/particles_support.cc
  testing/grouping_reference.cc
  testing/loaded_groups_reference.cc
  testing/snapshot_support.cc
  testing/count_rule_reference.cc
  testing/count_rule_cases.cc
  GPU_SOURCES
  testing/count_rule_runner_gpu.cu
  LINKS
  fluidity_grid_testing
)

fluidity_add_test(
  particles_support_test SOURCES testing/particles_support.test.cc LABEL cpu LINKS fluidity_particles_test_support
)

fluidity_add_test(
  particles_snapshot_test SOURCES particles_snapshot.test.cc LABEL cpu LINKS fluidity_particles_test_support
)
fluidity_add_test(
  particles_test SOURCES particles.test.cc LABEL cpu LINKS fluidity_particles_test_support
)
fluidity_add_test(
  particles_check_particles_test
  SOURCES particles.check_particles.test.cc
  LABEL cpu
  LINKS fluidity_particles_test_support
)
fluidity_add_test(particles_compute_amounts_test SOURCES particles.compute_amounts.test.cc LABEL cpu)
fluidity_add_test(
  particles_no_gpu_test SOURCES particles.no_gpu.test.cc LABEL no_gpu LINKS fluidity_particles_test_support
)

fluidity_add_test(
  grouping_reference_test SOURCES testing/grouping_reference.test.cc LABEL cpu LINKS fluidity_particles_test_support
)
fluidity_add_test(
  loaded_groups_reference_test
  SOURCES testing/loaded_groups_reference.test.cc
  LABEL cpu
  LINKS fluidity_particles_test_support
)
fluidity_add_test(newest_values_model_test SOURCES testing/newest_values_model.test.cc LABEL cpu)

fluidity_add_test(
  count_rule_reference_test
  SOURCES testing/count_rule_reference.test.cc
  LABEL cpu
  LINKS fluidity_particles_test_support
)
