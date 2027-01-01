add_test(NAME vurigami_coverage_reporter COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_coverage.py")
set_tests_properties(vurigami_coverage_reporter PROPERTIES LABELS cpu TIMEOUT 30)

if(NOT EMSCRIPTEN)
    add_executable(vurigami_core_adapter core/adapter.cpp)
    target_include_directories(vurigami_core_adapter PRIVATE support)
    target_link_libraries(vurigami_core_adapter PRIVATE Vurigami::Core)
    vurigami_configure_target(vurigami_core_adapter)
    add_test(NAME vurigami_core_conformance COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/conformance/run.py" --core
        --adapter $<TARGET_FILE:vurigami_core_adapter>)
    set_tests_properties(vurigami_core_conformance PROPERTIES TIMEOUT 180 LABELS "cpu;core")
endif()

if(VURIGAMI_BUILD_WEBGPU)
    find_package(Threads REQUIRED)
    add_subdirectory(webgpu)
endif()

if(VURIGAMI_BUILD_VULKAN AND VURIGAMI_BUILD_WEBGPU)
    add_executable(vurigami_combined_contract combined/main.cpp)
    target_link_libraries(vurigami_combined_contract PRIVATE Vurigami::Vulkan Vurigami::WebGPU)
    vurigami_configure_target(vurigami_combined_contract)
    add_test(NAME vurigami_combined_contract COMMAND vurigami_combined_contract)
    set_tests_properties(vurigami_combined_contract PROPERTIES LABELS cpu)
endif()

if(NOT VURIGAMI_BUILD_VULKAN)
    return()
endif()
find_package(Threads REQUIRED)

set(library_source_dir "${Vurigami_SOURCE_DIR}/backends/vulkan")

add_executable(vurigami_contract contract.cpp)
target_link_libraries(vurigami_contract PRIVATE Vurigami::Vulkan)
vurigami_configure_target(vurigami_contract)
add_test(NAME vurigami_contract COMMAND vurigami_contract)

add_executable(vurigami_test_adapter adapters/cpp.cpp support/mock_vulkan.cpp)
target_include_directories(vurigami_test_adapter PRIVATE
    support "${library_source_dir}/src"
)
target_link_libraries(vurigami_test_adapter PRIVATE Vurigami::Vulkan Threads::Threads)
vurigami_configure_target(vurigami_test_adapter)

add_test(NAME vurigami_conformance COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/conformance/run.py"
    --adapter $<TARGET_FILE:vurigami_test_adapter>
)
set_tests_properties(vurigami_conformance PROPERTIES TIMEOUT 180 LABELS cpu)
add_test(NAME vurigami_oracles_and_protocol COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/conformance/test_protocol.py"
    $<TARGET_FILE:vurigami_test_adapter>
)
set_tests_properties(vurigami_contract vurigami_oracles_and_protocol PROPERTIES LABELS cpu TIMEOUT 60)

if(VURIGAMI_GPU_TESTS)
    add_executable(vurigami_gpu_adapter adapters/gpu.cpp)
    target_include_directories(vurigami_gpu_adapter PRIVATE
        support "${library_source_dir}/examples" "${library_source_dir}/src"
    )
    target_link_libraries(vurigami_gpu_adapter PRIVATE Vurigami::Vulkan)
    vurigami_configure_target(vurigami_gpu_adapter)
    add_test(NAME vurigami_gpu_shaders COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/conformance/gpu.py"
        --vulkan --adapter $<TARGET_FILE:vurigami_gpu_adapter>
        --report "${Vurigami_BINARY_DIR}/gpu-conformance.json"
    )
    set_tests_properties(vurigami_gpu_shaders PROPERTIES LABELS gpu TIMEOUT 900)
    add_test(NAME vurigami_gpu_public_api COMMAND vurigami_vulkan_example)
    set_tests_properties(vurigami_gpu_public_api PROPERTIES LABELS gpu TIMEOUT 180)
endif()
