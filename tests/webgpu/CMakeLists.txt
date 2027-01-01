add_executable(vurigami_webgpu_test_adapter adapters/cpp.cpp support/mock_webgpu.cpp)
target_include_directories(vurigami_webgpu_test_adapter PRIVATE
    support "${Vurigami_SOURCE_DIR}/tests/support" "${Vurigami_SOURCE_DIR}/backends/webgpu/src")
target_link_libraries(vurigami_webgpu_test_adapter PRIVATE Vurigami::WebGPU Threads::Threads)
vurigami_configure_target(vurigami_webgpu_test_adapter)
if(EMSCRIPTEN)
    target_link_options(vurigami_webgpu_test_adapter PRIVATE
        -sMODULARIZE -sEXPORT_NAME=createVurigamiTests -sALLOW_MEMORY_GROWTH -sENVIRONMENT=web,node
        "-sEXPORTED_FUNCTIONS=['_main','_vurigami_request','_malloc','_free']"
        "-sEXPORTED_RUNTIME_METHODS=['ccall','lengthBytesUTF8','stringToUTF8','UTF8ToString']")
    list(GET CMAKE_CROSSCOMPILING_EMULATOR 0 NODE_EXECUTABLE)
    configure_file(wasm_adapter.sh.in wasm_adapter @ONLY)
    file(CHMOD "${CMAKE_CURRENT_BINARY_DIR}/wasm_adapter"
        PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
    set(adapter "${CMAKE_CURRENT_BINARY_DIR}/wasm_adapter")
    set(mode --wasm)
else()
    set(adapter $<TARGET_FILE:vurigami_webgpu_test_adapter>)
endif()
add_test(NAME webgpu_conformance COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/conformance/run.py" ${mode}
    --adapter "${adapter}" --report "${Vurigami_BINARY_DIR}/webgpu-conformance.json")
add_test(NAME webgpu_protocol_and_oracles COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/conformance/test_protocol.py" "${adapter}")
set_tests_properties(webgpu_conformance webgpu_protocol_and_oracles PROPERTIES LABELS "cpu;webgpu" TIMEOUT 180)
add_test(NAME webgpu_bootstrap COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/test_bootstrap.py")
set_tests_properties(webgpu_bootstrap PROPERTIES LABELS "cpu;webgpu" TIMEOUT 30)

add_executable(webgpu_timing_test timing.cpp)
target_include_directories(webgpu_timing_test PRIVATE "${Vurigami_SOURCE_DIR}/tools/webgpu")
target_link_libraries(webgpu_timing_test PRIVATE Vurigami::Core)
vurigami_configure_target(webgpu_timing_test)
add_test(NAME webgpu_timing COMMAND webgpu_timing_test)
set_tests_properties(webgpu_timing PROPERTIES LABELS "cpu;webgpu" TIMEOUT 30)

if(VURIGAMI_WEBGPU_GPU_TESTS AND NOT EMSCRIPTEN)
    register_format_tests(webgpu vurigami_webgpu_gpu_adapter)
    add_executable(webgpu_formats ../formats.cpp)
    target_include_directories(webgpu_formats PRIVATE "${Vurigami_SOURCE_DIR}/backends/webgpu/examples")
    target_compile_definitions(webgpu_formats PRIVATE TEST_WEBGPU)
    target_compile_features(webgpu_formats PRIVATE cxx_std_20)
    target_link_libraries(webgpu_formats PRIVATE Vurigami::WebGPU Threads::Threads)
    vurigami_configure_target(webgpu_formats)
    add_test(NAME webgpu_formats COMMAND webgpu_formats)
    set_tests_properties(webgpu_formats PROPERTIES LABELS "gpu;webgpu" TIMEOUT 180
        ENVIRONMENT "VURIGAMI_ALLOW_ANY_ADAPTER=1")
endif()
