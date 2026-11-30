fluidity_add_headers(
  failure_mapping.h
  material_set.h
  transfer_error.h
  transfer_message.h
  transfer_settings.h
)

target_sources(fluidity PRIVATE material_set.cc transfer_message.cc)

fluidity_add_test(failure_mapping_test SOURCES failure_mapping.test.cc LABEL cpu)
fluidity_add_test(material_set_test SOURCES material_set.test.cc LABEL cpu)
fluidity_add_test(transfer_error_shared_gpu_compile_test SOURCES transfer_error.shared.gpu_compile.test.cu LABEL no_gpu)
fluidity_add_test(transfer_message_test SOURCES transfer_message.test.cc LABEL cpu)
