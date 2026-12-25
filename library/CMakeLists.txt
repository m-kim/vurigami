add_library(origami_vulkan STATIC)
add_library(Origami::Vulkan ALIAS origami_vulkan)

target_sources(origami_vulkan
    PRIVATE
        src/vulkan.cpp
        src/internal/tn/model.cpp
        src/internal/nt/model.cpp
    PUBLIC
        FILE_SET public_headers TYPE HEADERS
        BASE_DIRS include
        FILES include/origami/vulkan.hpp
)
target_compile_features(origami_vulkan PUBLIC cxx_std_17)
target_include_directories(origami_vulkan PRIVATE src/internal/tn src/internal/nt)
target_link_libraries(origami_vulkan PUBLIC Vulkan::Vulkan)
set_target_properties(origami_vulkan PROPERTIES EXPORT_NAME Vulkan POSITION_INDEPENDENT_CODE ON)
vurigami_configure_target(origami_vulkan)

if(VURIGAMI_ENABLE_INSTALL)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)
    set(package_install_dir "${CMAKE_INSTALL_LIBDIR}/cmake/OrigamiVulkan")

    install(TARGETS origami_vulkan EXPORT OrigamiVulkanTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        FILE_SET public_headers DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    )
    install(FILES README.md LICENSE LICENSE.NVIDIA provenance.json
        DESTINATION "${CMAKE_INSTALL_DATADIR}/origami-vulkan"
    )
    install(EXPORT OrigamiVulkanTargets NAMESPACE Origami:: DESTINATION "${package_install_dir}")
    configure_package_config_file(cmake/OrigamiVulkanConfig.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/OrigamiVulkanConfig.cmake"
        INSTALL_DESTINATION "${package_install_dir}"
    )
    write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/OrigamiVulkanConfigVersion.cmake"
        VERSION "${Vurigami_VERSION}" COMPATIBILITY SameMajorVersion
    )
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/OrigamiVulkanConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/OrigamiVulkanConfigVersion.cmake"
        DESTINATION "${package_install_dir}"
    )
endif()
