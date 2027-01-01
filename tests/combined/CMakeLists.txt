cmake_minimum_required(VERSION 3.23)
project(VurigamiCombinedConsumer LANGUAGES CXX)
include(CTest)
# A Core request must not import the GPU backends from a combined install.
find_package(Vurigami 0.1 CONFIG REQUIRED COMPONENTS Core)
if(NOT TARGET Vurigami::Core OR TARGET Vurigami::Vulkan OR TARGET Vurigami::WebGPU)
    message(FATAL_ERROR "Unexpected targets from Vurigami Core")
endif()
# A subsequent request without a component list should add both backends.
find_package(Vurigami 0.1 CONFIG REQUIRED)
add_executable(combined_consumer main.cpp)
target_link_libraries(combined_consumer PRIVATE Vurigami::Vulkan Vurigami::WebGPU)
add_test(NAME combined_consumer COMMAND combined_consumer)
