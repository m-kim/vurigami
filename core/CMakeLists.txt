add_library(vurigami_core STATIC src/tn/model.cpp src/nt/model.cpp)
add_library(Vurigami::Core ALIAS vurigami_core)
target_compile_features(vurigami_core PUBLIC cxx_std_17)
if(EMSCRIPTEN)
    target_compile_options(vurigami_core PUBLIC -fexceptions)
    target_link_options(vurigami_core PUBLIC -fexceptions -sDISABLE_EXCEPTION_CATCHING=0)
endif()
target_sources(vurigami_core PUBLIC
    FILE_SET public_headers TYPE HEADERS BASE_DIRS include FILES
        include/vurigami/core/gemm.hpp include/vurigami/core/layouts.hpp
        include/vurigami/core/plan.hpp include/vurigami/core/portable.hpp
        include/vurigami/core/tn/vurigami_sk.hpp
        include/vurigami/core/nt/vurigami_nt.hpp
)
set_target_properties(vurigami_core PROPERTIES EXPORT_NAME Core POSITION_INDEPENDENT_CODE ON)
vurigami_configure_target(vurigami_core)

if(VURIGAMI_ENABLE_INSTALL)
    install(FILES ../LICENSE provenance.json
        DESTINATION "${CMAKE_INSTALL_DATADIR}/vurigami-core")
endif()
