add_library(vurigami_vulkan STATIC)
add_library(Vurigami::Vulkan ALIAS vurigami_vulkan)

target_sources(vurigami_vulkan
    PRIVATE
        src/kernels.cpp
        src/vulkan.cpp
    PUBLIC
        FILE_SET public_headers TYPE HEADERS
        BASE_DIRS include
        FILES include/vurigami/vulkan.hpp
)
target_compile_features(vurigami_vulkan PUBLIC cxx_std_17)
target_link_libraries(vurigami_vulkan PUBLIC Vulkan::Vulkan Vurigami::Core)
set_target_properties(vurigami_vulkan PROPERTIES EXPORT_NAME Vulkan POSITION_INDEPENDENT_CODE ON)
vurigami_configure_target(vurigami_vulkan)

if(VURIGAMI_ENABLE_INSTALL)
    install(FILES README.md LICENSE LICENSE.NVIDIA provenance.json
        DESTINATION "${CMAKE_INSTALL_DATADIR}/vurigami-vulkan")
endif()
