cmake_minimum_required(VERSION 3.23)

project(Vurigami VERSION 0.1.0 DESCRIPTION "Floor-raising GEMM library" LANGUAGES CXX)

if(PROJECT_IS_TOP_LEVEL)
    include(CTest)
endif()

if(EMSCRIPTEN)
    set(vurigami_default_vulkan OFF)
    set(vurigami_default_webgpu ON)
else()
    set(vurigami_default_vulkan ON)
    set(vurigami_default_webgpu OFF)
endif()
option(VURIGAMI_BUILD_VULKAN "Build the Vulkan backend" ${vurigami_default_vulkan})
option(VURIGAMI_BUILD_WEBGPU "Build the WebGPU backend" ${vurigami_default_webgpu})
option(VURIGAMI_WEBGPU_GPU_TESTS "Register physical WebGPU GPU tests" OFF)
option(VURIGAMI_BUILD_BENCHMARKS "Build timing tools for enabled backends" OFF)
option(VURIGAMI_BUILD_EXAMPLES "Build examples for enabled backends" ${PROJECT_IS_TOP_LEVEL})
option(VURIGAMI_GPU_TESTS "Register physical Vulkan GPU tests" OFF)
option(VURIGAMI_ENABLE_COVERAGE "Instrument project targets with GCC/gcov" OFF)
option(VURIGAMI_ENABLE_SANITIZERS "Enable address and undefined-behavior sanitizers" OFF)
option(VURIGAMI_ENABLE_INSTALL "Generate library installation and package rules" ${PROJECT_IS_TOP_LEVEL})

include(cmake/VurigamiCompilerOptions.cmake)
if(VURIGAMI_ENABLE_INSTALL)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)
endif()
add_subdirectory(core)

if(VURIGAMI_BUILD_VULKAN)
    find_package(Vulkan REQUIRED)
    add_subdirectory(backends/vulkan)
endif()

if(VURIGAMI_BUILD_VULKAN AND (VURIGAMI_BUILD_EXAMPLES OR (PROJECT_IS_TOP_LEVEL AND BUILD_TESTING AND VURIGAMI_GPU_TESTS)))
    add_subdirectory(backends/vulkan/examples)
endif()

if(VURIGAMI_BUILD_WEBGPU)
    if(EMSCRIPTEN)
        set(EMDAWNWEBGPU_PORT "emdawnwebgpu" CACHE STRING "Emdawnwebgpu port name or pinned local port file")
    else()
        find_package(Threads REQUIRED)
        find_package(Dawn CONFIG REQUIRED)
    endif()
    add_subdirectory(backends/webgpu)
endif()

if(VURIGAMI_ENABLE_INSTALL)
    set(vurigami_package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/Vurigami")
    set(vurigami_components "")
    # Keep the exports separate so a consumer can load just one backend's SDK.
    foreach(library IN ITEMS vurigami_core vurigami_vulkan vurigami_webgpu)
        if(TARGET ${library})
            get_target_property(component ${library} EXPORT_NAME)
            list(APPEND vurigami_components "${component}")
            install(TARGETS ${library} EXPORT Vurigami-${component}Targets
                ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
                FILE_SET public_headers DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
            install(EXPORT Vurigami-${component}Targets NAMESPACE Vurigami::
                DESTINATION "${vurigami_package_dir}")
        endif()
    endforeach()
    configure_package_config_file(cmake/VurigamiConfig.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/VurigamiConfig.cmake"
        INSTALL_DESTINATION "${vurigami_package_dir}")
    write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/VurigamiConfigVersion.cmake"
        VERSION "${Vurigami_VERSION}" COMPATIBILITY SameMajorVersion)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/VurigamiConfig.cmake"
                  "${CMAKE_CURRENT_BINARY_DIR}/VurigamiConfigVersion.cmake"
        DESTINATION "${vurigami_package_dir}")
endif()

if(PROJECT_IS_TOP_LEVEL AND BUILD_TESTING)
    find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)
    add_subdirectory(tests)
endif()

if(VURIGAMI_BUILD_WEBGPU AND (VURIGAMI_BUILD_EXAMPLES OR VURIGAMI_WEBGPU_GPU_TESTS))
    add_subdirectory(backends/webgpu/examples)
endif()

if(VURIGAMI_BUILD_WEBGPU AND VURIGAMI_BUILD_BENCHMARKS)
    add_subdirectory(tools/webgpu)
endif()

if(VURIGAMI_BUILD_VULKAN AND VURIGAMI_BUILD_BENCHMARKS)
    add_subdirectory(tools/vulkan)
endif()
