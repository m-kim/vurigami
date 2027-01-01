add_executable(vurigami_webgpu_bench bench.cpp)
target_include_directories(vurigami_webgpu_bench BEFORE PRIVATE
    "${Vurigami_SOURCE_DIR}/backends/webgpu/include"
    "${Vurigami_SOURCE_DIR}/tests/support" "${Vurigami_SOURCE_DIR}/backends/webgpu/examples")
target_link_libraries(vurigami_webgpu_bench PRIVATE Vurigami::WebGPU)
target_compile_features(vurigami_webgpu_bench PRIVATE cxx_std_20)
vurigami_configure_target(vurigami_webgpu_bench)
if(EMSCRIPTEN)
    find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)
    target_link_options(vurigami_webgpu_bench PRIVATE
        -sASYNCIFY -sASYNCIFY_STACK_SIZE=131072 -sMODULARIZE -sEXPORT_NAME=createVurigamiBench
        -sALLOW_MEMORY_GROWTH -sENVIRONMENT=web,node
        "-sEXPORTED_FUNCTIONS=['_main','_vurigami_bench_request','_malloc','_free']"
        "-sEXPORTED_RUNTIME_METHODS=['ccall','lengthBytesUTF8','stringToUTF8','UTF8ToString']")
    configure_file(bench.html "${Vurigami_BINARY_DIR}/bench.html" COPYONLY)
    add_custom_target(vurigami_benchmark_site
        COMMAND "${Python3_EXECUTABLE}" "${Vurigami_SOURCE_DIR}/site/build.py"
            --build "${Vurigami_BINARY_DIR}"
        DEPENDS vurigami_webgpu_bench
        COMMENT "Packaging the Vurigami browser benchmark and build provenance"
        VERBATIM)
endif()
