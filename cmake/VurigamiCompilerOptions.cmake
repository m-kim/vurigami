include_guard(GLOBAL)

if(EMSCRIPTEN AND (VURIGAMI_ENABLE_COVERAGE OR VURIGAMI_ENABLE_SANITIZERS))
    message(FATAL_ERROR "Coverage and sanitizer instrumentation currently require a native toolchain")
endif()

if(VURIGAMI_ENABLE_COVERAGE AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    message(FATAL_ERROR "VURIGAMI_ENABLE_COVERAGE requires GCC/gcov")
endif()
if(VURIGAMI_ENABLE_SANITIZERS AND NOT CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
    message(FATAL_ERROR "VURIGAMI_ENABLE_SANITIZERS requires GCC or Clang")
endif()

# Project-only diagnostics and instrumentation; no global compiler flag changes.
function(vurigami_configure_target target)
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_options(${target} PRIVATE
        "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall;-Wextra;-Wno-missing-field-initializers;-Wno-misleading-indentation>"
    )

    # Static archives need their consumers to link the instrumentation runtime.
    get_target_property(target_type ${target} TYPE)
    if(target_type STREQUAL "STATIC_LIBRARY")
        set(link_scope PUBLIC)
    else()
        set(link_scope PRIVATE)
    endif()
    if(VURIGAMI_ENABLE_COVERAGE)
        target_compile_options(${target} PRIVATE --coverage -O0 -g)
        target_link_options(${target} ${link_scope} --coverage)
    endif()
    if(VURIGAMI_ENABLE_SANITIZERS)
        target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(${target} ${link_scope} -fsanitize=address,undefined)
    endif()
endfunction()
