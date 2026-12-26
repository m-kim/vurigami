# Building Vurigami

The repository root is the CMake entry point. `library/` defines the library
target, `core/` defines `Origami::Core`, `library/examples/` defines the caller-owned example, `tests/` owns
conformance tests, and `cmake/` holds project build settings. Historical experiment
targets are outside this build. The old experimental root CMake file is retained
in local migration evidence under `results/cmake-migration/`.

Requires CMake 3.23+, a C++17 compiler, a Vulkan loader and headers containing
`VK_KHR_cooperative_matrix`. Embedded shaders require no shader compiler or CUDA.
Tests require Python 3.9+ and threads, with no external Python packages.

## Presets

Presets use Ninja. From the root:

```sh
cmake --preset debug
cmake --build --preset debug -j 4
ctest --preset debug
```

| Preset | Purpose | Build directory |
|---|---|---|
| debug | Debug library, example and CPU tests | build/debug |
| release | Release library, example and CPU tests | build/release |
| coverage | GCC/gcov instrumentation, CPU tests | build/coverage |
| sanitizers | Address/undefined-behavior and leak checks | build/sanitizers |
| gpu | Release with explicit physical GPU tests and Vulkan validation | build/gpu |

Build and test preset names match configure preset names. The `gpu` test preset
runs only GPU-labeled tests, requires the supported device and Khronos validation
layer, and enables synchronization validation. Run `ctest --test-dir build/gpu`
to run CPU and GPU tests together. See [the test guide](../tests/README.md) for
coverage and mutation reports.

Custom SDK settings can be passed at configure time:

```sh
cmake --preset debug -DVulkan_INCLUDE_DIR=/path/to/include \
  -DVulkan_LIBRARY=/path/to/libvulkan.so
```

For persistent machine-specific settings, create an untracked
`CMakeUserPresets.json` inheriting a checked-in preset. Build trees, local presets
and downloaded SDKs are excluded from Git.

## Other generators and options

Presets are optional. A normal out-of-source build works with any supported
generator; dependencies and settings are scoped to targets:

```sh
cmake -S . -B build/local -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=OFF -DVURIGAMI_BUILD_EXAMPLES=OFF
cmake --build build/local -j 4
cmake --install build/local --prefix "$PWD/build/install/local"
```

For a multi-configuration generator, pass `--config Release` to build, test
(`ctest -C Release`) and install instead of setting `CMAKE_BUILD_TYPE`.

| Option | Default in a standalone build | Meaning |
|---|---|---|
| VURIGAMI_BUILD_VULKAN | ON | Build Vulkan; OFF permits an SDK-free core build |
| BUILD_TESTING | ON | Register maintained tests using CTest |
| VURIGAMI_BUILD_EXAMPLES | ON | Build the complete caller-owned example |
| VURIGAMI_GPU_TESTS | OFF | Build/register physical GPU tests when testing is enabled |
| VURIGAMI_ENABLE_COVERAGE | OFF | GCC/gcov instrumentation |
| VURIGAMI_ENABLE_SANITIZERS | OFF | GCC/Clang address and undefined-behavior instrumentation |
| VURIGAMI_ENABLE_INSTALL | ON | Export/install headers, archive and CMake package |

Coverage and sanitizer presets disable installation. Ordinary library builds
have no instrumentation flags. The root layout replaces the former
`cmake -S library` entry point and `ORIGAMI_*` build options.

## Installed and embedded consumers

Install a normal build and point `CMAKE_PREFIX_PATH` at its prefix:

```sh
cmake --preset release
cmake --build --preset release -j 4
cmake --install build/release
cmake -S tests/consumer -B build/consumer \
  -DCMAKE_PREFIX_PATH="$PWD/build/install/release"
cmake --build build/consumer -j 4
```

The existing package and C++ interface names remain compatible:

```cmake
find_package(OrigamiVulkan 0.1 CONFIG REQUIRED)
target_link_libraries(my_application PRIVATE Origami::Vulkan)
```

An application can instead embed the repository root with `add_subdirectory()`
or `FetchContent_MakeAvailable()` and link the same target. Tests are registered
only when Vurigami is the top-level project; examples and installation default
off when embedded. Python is therefore unnecessary for an embedded library build,
even if the parent project enables its own tests. No global C++ standard,
compiler flags or output directories are imposed on the parent.

Public headers use a CMake header file set; installation exports a relocatable
target with its C++17 and Vulkan usage requirements. Core headers are installed in `include/origami/core`; backend internals, tests
and their dependencies are not installed. The source-distribution helper packages
the root CMake files and tests along with the library.
