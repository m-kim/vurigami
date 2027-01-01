file(READ "${CMAKE_CURRENT_SOURCE_DIR}/shaders/portable.wgsl" PORTABLE_WGSL)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/shaders/gemm.wgsl" GEMM_WGSL)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/shaders/reduce.wgsl" REDUCE_WGSL)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS shaders/portable.wgsl shaders/gemm.wgsl shaders/reduce.wgsl)
configure_file(src/shaders.hpp.in generated/shaders.hpp @ONLY)

add_library(origami_webgpu STATIC src/webgpu.cpp src/shader_source.hpp)
add_library(Origami::WebGPU ALIAS origami_webgpu)
# Prefer this checkout over an older installation inherited from a parent project.
target_include_directories(origami_webgpu BEFORE PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_sources(origami_webgpu PUBLIC FILE_SET public_headers TYPE HEADERS
    BASE_DIRS include FILES include/origami/webgpu.hpp)
target_compile_features(origami_webgpu PUBLIC cxx_std_17)
target_include_directories(origami_webgpu PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_link_libraries(origami_webgpu PUBLIC Origami::Core)
if(EMSCRIPTEN)
    target_compile_options(origami_webgpu PUBLIC "$<BUILD_INTERFACE:--use-port=${EMDAWNWEBGPU_PORT}>")
    target_link_options(origami_webgpu PUBLIC "$<BUILD_INTERFACE:--use-port=${EMDAWNWEBGPU_PORT}>")
else()
    target_link_libraries(origami_webgpu PUBLIC dawn::webgpu_dawn)
endif()
set_target_properties(origami_webgpu PROPERTIES EXPORT_NAME WebGPU POSITION_INDEPENDENT_CODE ON)
vurigami_configure_target(origami_webgpu)

if(VURIGAMI_ENABLE_INSTALL)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)
    set(package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/OrigamiWebGPU")
    install(TARGETS origami_webgpu EXPORT OrigamiWebGPUTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        FILE_SET public_headers DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
    install(EXPORT OrigamiWebGPUTargets NAMESPACE Origami:: DESTINATION "${package_dir}")
    configure_package_config_file(cmake/OrigamiWebGPUConfig.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/OrigamiWebGPUConfig.cmake" INSTALL_DESTINATION "${package_dir}")
    write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/OrigamiWebGPUConfigVersion.cmake"
        VERSION "${Vurigami_VERSION}" COMPATIBILITY SameMajorVersion)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/OrigamiWebGPUConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/OrigamiWebGPUConfigVersion.cmake" DESTINATION "${package_dir}")
    install(FILES LICENSE LICENSE.NVIDIA DESTINATION "${CMAKE_INSTALL_DATADIR}/origami-webgpu")
endif()
