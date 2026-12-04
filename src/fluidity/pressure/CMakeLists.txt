fluidity_add_headers(
  failure_mapping.h
  pressure_error.h
  pressure_error_message.h
)

target_sources(fluidity PRIVATE pressure_error_message.cc)

fluidity_add_test(pressure_failure_mapping_test SOURCES failure_mapping.test.cc LABEL cpu)
fluidity_add_test(pressure_error_message_test SOURCES pressure_error_message.test.cc LABEL cpu)
fluidity_add_test(
  pressure_error_shared_gpu_compile_test
  SOURCES pressure_error.shared.gpu_compile.test.cu
  LABEL no_gpu
)
