add_executable(origami_gpu_adapter "${Vurigami_SOURCE_DIR}/tests/webgpu/adapters/gpu.cpp")
target_include_directories(origami_gpu_adapter BEFORE PRIVATE
    "${Vurigami_SOURCE_DIR}/backends/webgpu/include"
    "${Vurigami_SOURCE_DIR}/tests/support" "${CMAKE_CURRENT_SOURCE_DIR}"
    "${Vurigami_SOURCE_DIR}/backends/webgpu/src")
target_link_libraries(origami_gpu_adapter PRIVATE Origami::WebGPU)
target_compile_features(origami_gpu_adapter PRIVATE cxx_std_20)
vurigami_configure_target(origami_gpu_adapter)
if(EMSCRIPTEN)
    target_link_options(origami_gpu_adapter PRIVATE
        -sASYNCIFY -sASYNCIFY_STACK_SIZE=131072 -sMODULARIZE -sEXPORT_NAME=createOrigamiGPU
        -sALLOW_MEMORY_GROWTH -sENVIRONMENT=web,node
        "-sEXPORTED_FUNCTIONS=['_main','_origami_gpu_request','_malloc','_free']"
        "-sEXPORTED_RUNTIME_METHODS=['ccall','lengthBytesUTF8','stringToUTF8','UTF8ToString']")
    set(VURIGAMI_BROWSER_CPU_SCRIPT "")
    if(TARGET origami_test_adapter)
        set(VURIGAMI_BROWSER_CPU_SCRIPT "<script src=\"tests/webgpu/origami_test_adapter.js\"></script>")
    endif()
    configure_file(index.html "${Vurigami_BINARY_DIR}/index.html" @ONLY)
    configure_file(browser.js "${Vurigami_BINARY_DIR}/browser.js" COPYONLY)
elseif(VURIGAMI_WEBGPU_GPU_TESTS AND PROJECT_IS_TOP_LEVEL AND BUILD_TESTING)
    add_test(NAME webgpu_gpu_numerics COMMAND "${Python3_EXECUTABLE}"
        "${Vurigami_SOURCE_DIR}/tests/conformance/gpu.py"
        --adapter $<TARGET_FILE:origami_gpu_adapter>
        --report "${Vurigami_BINARY_DIR}/webgpu-gpu-conformance.json")
    set_tests_properties(webgpu_gpu_numerics PROPERTIES LABELS "gpu;webgpu" TIMEOUT 900)
endif()
