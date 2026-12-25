cmake_minimum_required(VERSION 3.23)

project(Vurigami VERSION 0.1.0 DESCRIPTION "Floor-raising Vulkan GEMM library" LANGUAGES CXX)

if(PROJECT_IS_TOP_LEVEL)
    include(CTest)
endif()

option(VURIGAMI_BUILD_EXAMPLES "Build the caller-owned Vulkan example" ${PROJECT_IS_TOP_LEVEL})
option(VURIGAMI_GPU_TESTS "Register tests requiring the supported physical GPU" OFF)
option(VURIGAMI_ENABLE_COVERAGE "Instrument project targets with GCC/gcov" OFF)
option(VURIGAMI_ENABLE_SANITIZERS "Enable address and undefined-behavior sanitizers" OFF)
option(VURIGAMI_ENABLE_INSTALL "Generate library installation and package rules" ${PROJECT_IS_TOP_LEVEL})

include(cmake/VurigamiCompilerOptions.cmake)
find_package(Vulkan REQUIRED)

add_subdirectory(library)

if(VURIGAMI_BUILD_EXAMPLES OR (PROJECT_IS_TOP_LEVEL AND BUILD_TESTING AND VURIGAMI_GPU_TESTS))
    add_subdirectory(library/examples)
endif()

if(PROJECT_IS_TOP_LEVEL AND BUILD_TESTING)
    add_subdirectory(tests)
endif()
