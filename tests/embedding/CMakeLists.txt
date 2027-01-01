cmake_minimum_required(VERSION 3.23)
project(VurigamiEmbeddedConsumer LANGUAGES CXX)

# A parent enables its own tests and chooses its own language settings.
include(CTest)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_EXTENSIONS ON)
add_subdirectory(../.. vurigami EXCLUDE_FROM_ALL)

if(TARGET vurigami_test_adapter OR TARGET vurigami_vulkan_example OR DEFINED Python3_EXECUTABLE)
    message(FATAL_ERROR "Embedded Vurigami unexpectedly enabled tests, examples or Python")
endif()
if(VURIGAMI_ENABLE_INSTALL)
    message(FATAL_ERROR "Embedded Vurigami unexpectedly enabled installation")
endif()
if(NOT CMAKE_CXX_STANDARD EQUAL 20 OR NOT CMAKE_CXX_EXTENSIONS)
    message(FATAL_ERROR "Vurigami changed the parent's language settings")
endif()

add_executable(embedded_consumer ../consumer/main.cpp)
target_link_libraries(embedded_consumer PRIVATE Vurigami::Vulkan)
add_test(NAME embedded_consumer COMMAND embedded_consumer)
