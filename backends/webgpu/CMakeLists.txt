file(READ "${CMAKE_CURRENT_SOURCE_DIR}/shaders/portable.wgsl" PORTABLE_WGSL)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/shaders/edge.wgsl" EDGE_WGSL)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/shaders/gemm.wgsl" GEMM_WGSL)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/shaders/reduce.wgsl" REDUCE_WGSL)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS shaders/portable.wgsl shaders/edge.wgsl shaders/gemm.wgsl shaders/reduce.wgsl)
configure_file(src/shaders.hpp.in generated/shaders.hpp @ONLY)

add_library(vurigami_webgpu STATIC src/webgpu.cpp src/shader_source.hpp)
add_library(Vurigami::WebGPU ALIAS vurigami_webgpu)
# Prefer this checkout over an older installation inherited from a parent project.
target_include_directories(vurigami_webgpu BEFORE PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_sources(vurigami_webgpu PUBLIC FILE_SET public_headers TYPE HEADERS
    BASE_DIRS include FILES include/vurigami/webgpu.hpp)
target_compile_features(vurigami_webgpu PUBLIC cxx_std_17)
target_include_directories(vurigami_webgpu PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_link_libraries(vurigami_webgpu PUBLIC Vurigami::Core)
if(EMSCRIPTEN)
    target_compile_options(vurigami_webgpu PUBLIC "$<BUILD_INTERFACE:--use-port=${EMDAWNWEBGPU_PORT}>")
    target_link_options(vurigami_webgpu PUBLIC "$<BUILD_INTERFACE:--use-port=${EMDAWNWEBGPU_PORT}>")
else()
    target_link_libraries(vurigami_webgpu PUBLIC dawn::webgpu_dawn)
endif()
set_target_properties(vurigami_webgpu PROPERTIES EXPORT_NAME WebGPU POSITION_INDEPENDENT_CODE ON)
vurigami_configure_target(vurigami_webgpu)

if(VURIGAMI_ENABLE_INSTALL)
    install(FILES LICENSE LICENSE.NVIDIA
        DESTINATION "${CMAKE_INSTALL_DATADIR}/vurigami-webgpu")
endif()
