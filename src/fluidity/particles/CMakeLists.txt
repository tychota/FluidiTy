fluidity_add_headers(particle_fields.h particles_error.h particles_error_message.h split_and_merge_math.h)

target_sources(fluidity PRIVATE particles_error_message.cc)

fluidity_add_test(particle_fields_test SOURCES particle_fields.test.cc LABEL cpu)
fluidity_add_test(particles_error_test SOURCES particles_error.test.cc LABEL cpu)
fluidity_add_test(particles_shared_gpu_compile_test SOURCES particles.shared.gpu_compile.test.cu LABEL no_gpu)
fluidity_add_test(split_and_merge_math_test SOURCES split_and_merge_math.test.cc LABEL cpu)
