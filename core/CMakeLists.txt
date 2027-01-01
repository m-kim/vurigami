add_library(origami_core STATIC src/tn/model.cpp src/nt/model.cpp)
add_library(Origami::Core ALIAS origami_core)
target_compile_features(origami_core PUBLIC cxx_std_17)
if(EMSCRIPTEN)
    target_compile_options(origami_core PUBLIC -fexceptions)
    target_link_options(origami_core PUBLIC -fexceptions -sDISABLE_EXCEPTION_CATCHING=0)
endif()
target_sources(origami_core PUBLIC
    FILE_SET public_headers TYPE HEADERS BASE_DIRS include FILES
        include/origami/core/layouts.hpp
        include/origami/core/portable.hpp
        include/origami/core/tn/origami_sk.hpp
        include/origami/core/nt/origami_nt.hpp
)
set_target_properties(origami_core PROPERTIES EXPORT_NAME Core POSITION_INDEPENDENT_CODE ON)
vurigami_configure_target(origami_core)

if(VURIGAMI_ENABLE_INSTALL)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)
    set(package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/OrigamiCore")
    install(TARGETS origami_core EXPORT OrigamiCoreTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        FILE_SET public_headers DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    )
    install(EXPORT OrigamiCoreTargets NAMESPACE Origami:: DESTINATION "${package_dir}")
    configure_package_config_file(cmake/OrigamiCoreConfig.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/OrigamiCoreConfig.cmake"
        INSTALL_DESTINATION "${package_dir}"
    )
    write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/OrigamiCoreConfigVersion.cmake"
        VERSION "${Vurigami_VERSION}" COMPATIBILITY SameMajorVersion
    )
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/OrigamiCoreConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/OrigamiCoreConfigVersion.cmake" DESTINATION "${package_dir}")
    install(FILES ../LICENSE provenance.json DESTINATION "${CMAKE_INSTALL_DATADIR}/origami-core")
endif()
