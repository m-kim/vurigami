find_program(VURIGAMI_BENCH_GLSLC NAMES glslc
    HINTS "${Vurigami_SOURCE_DIR}/.deps/llama-vulkan-toolchain/usr/bin" REQUIRED)
get_filename_component(vurigami_glslc_bin "${VURIGAMI_BENCH_GLSLC}" DIRECTORY)
add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/initialize.inc"
    COMMAND "${CMAKE_COMMAND}" -E env
        "LD_LIBRARY_PATH=${vurigami_glslc_bin}/../lib/x86_64-linux-gnu:$ENV{LD_LIBRARY_PATH}"
        "${VURIGAMI_BENCH_GLSLC}" --target-env=vulkan1.3 -mfmt=num
        "${CMAKE_CURRENT_SOURCE_DIR}/initialize.comp" -o "${CMAKE_CURRENT_BINARY_DIR}/initialize.inc"
    DEPENDS initialize.comp VERBATIM)
add_executable(vurigami_vulkan_bench bench.cpp "${CMAKE_CURRENT_BINARY_DIR}/initialize.inc")
target_include_directories(vurigami_vulkan_bench PRIVATE
    "${Vurigami_SOURCE_DIR}/tests/support"
    "${Vurigami_SOURCE_DIR}/backends/vulkan/examples/support"
    "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(vurigami_vulkan_bench PRIVATE Vurigami::Vulkan)
target_compile_features(vurigami_vulkan_bench PRIVATE cxx_std_20)
vurigami_configure_target(vurigami_vulkan_bench)
