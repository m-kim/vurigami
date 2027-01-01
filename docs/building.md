# Building Vurigami

Configure from the repository root. `core/` defines `Vurigami::Core`;
`backends/vulkan/` and `backends/webgpu/` define independent GPU backends. The
historical experiments outside these directories are not build dependencies.
CMake 3.23+, C++17 and Python 3.9+ for tests are required. Native WebGPU GPU test
support uses C++20; the library itself remains C++17.

## Presets and dependencies

| Preset | Enabled components | Additional requirements |
|---|---|---|
| core | Core and 907 CPU cases | No GPU SDK |
| debug, release | Core + Vulkan | Vulkan headers and loader |
| coverage, sanitizers | Instrumented core + Vulkan | GCC/gcov or GCC/Clang sanitizers |
| gpu | Core + Vulkan, physical GPU tests | Supported GPU and validation layer |
| webgpu-native | Core + native WebGPU | Pinned Dawn SDK |
| webgpu-coverage, webgpu-sanitizers | Instrumented core + native WebGPU | GCC/gcov or sanitizers |
| webgpu-gpu | Core + WebGPU, physical GPU tests | Supported GPU |
| combined | Core + both native backends | Vulkan and Dawn SDKs |
| wasm | Core + WebGPU compiled to WebAssembly | Emscripten and Emdawnwebgpu |

Configure, build and test presets share names. Presets use Ninja, build under
`build/<preset>` and install under `build/install/<preset>`. The GPU test presets
select GPU-labeled tests; run CTest directly on their build tree for all tests.

```sh
cmake --preset release -DVulkan_INCLUDE_DIR=/path/to/include \
  -DVulkan_LIBRARY=/path/to/libvulkan.so
cmake --build --preset release -j 4
ctest --preset release
```

Vulkan needs headers with `VK_KHR_cooperative_matrix`. Shader binaries are
embedded. Neither native Vulkan nor WebGPU needs CUDA. WebGPU dependencies are
installed locally by `python3 tools/webgpu/bootstrap.py`; see
[WebGPU build details](webgpu-building.md). Custom Dawn installations use
`-DDawn_DIR=/path/to/lib/cmake/Dawn`.

## Options

| Option | Default | Meaning |
|---|---|---|
| VURIGAMI_BUILD_VULKAN | ON native, OFF Emscripten | Discover/build Vulkan backend |
| VURIGAMI_BUILD_WEBGPU | OFF native, ON Emscripten | Discover/build WebGPU backend |
| BUILD_TESTING | ON when top-level | Register maintained tests |
| VURIGAMI_BUILD_BENCHMARKS | OFF | Build timing tools for enabled backends; Vulkan initialization requires glslc |
| VURIGAMI_BUILD_EXAMPLES | ON when top-level | Build examples for enabled backends |
| VURIGAMI_GPU_TESTS | OFF | Register physical Vulkan tests |
| VURIGAMI_WEBGPU_GPU_TESTS | OFF | Register physical WebGPU tests |
| VURIGAMI_ENABLE_COVERAGE | OFF | GCC/gcov instrumentation |
| VURIGAMI_ENABLE_SANITIZERS | OFF | Address/undefined-behavior instrumentation |
| VURIGAMI_ENABLE_INSTALL | ON when top-level | Install the Vurigami package and enabled targets |

Core is always built. Set both backend options OFF for an SDK-free build. A
WebGPU-only build never discovers Vulkan; a Vulkan-only build never discovers
Dawn. A build tree uses one toolchain: native and Wasm require separate trees.
Instrumentation presets disable installation and are native-only.

Ordinary out-of-source builds with other CMake generators are supported:

```sh
cmake -S . -B build/local -DBUILD_TESTING=OFF \
  -DVURIGAMI_BUILD_EXAMPLES=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build/local -j 4
cmake --install build/local --prefix "$PWD/build/install/local"
```

For multi-configuration generators, select `--config Release` at build/install
and `ctest -C Release` instead of setting `CMAKE_BUILD_TYPE`.

## Installed and embedded consumers

Set `CMAKE_PREFIX_PATH` to the installation prefix or `Vurigami_DIR` to the
directory containing `VurigamiConfig.cmake`. Headers, archives and package
metadata are relocatable.

```cmake
find_package(Vurigami 0.1 CONFIG REQUIRED COMPONENTS Vulkan WebGPU)
target_link_libraries(my_application PRIVATE Vurigami::Vulkan Vurigami::WebGPU)
```

`find_package(Vurigami CONFIG REQUIRED)` loads all installed components.
Request `COMPONENTS Vulkan` to avoid looking for Dawn, or `COMPONENTS WebGPU`
to avoid looking for Vulkan. Both include `Vurigami::Core`. For SDK-free
selection and scheduling use `COMPONENTS Core` and link `Vurigami::Core`.

```sh
cmake --install build/combined
cmake -S tests/combined -B build/combined-consumer \
  -DCMAKE_PREFIX_PATH="$PWD/build/install/combined" \
  -DDawn_DIR="$PWD/.deps/webgpu/dawn/lib64/cmake/Dawn"
cmake --build build/combined-consumer -j 4
ctest --test-dir build/combined-consumer --output-on-failure
```

`tests/core/consumer`, `tests/consumer` and `tests/webgpu/consumer` also validate
individual installed components. WebGPU uses the `vurigami::webgpu` namespace;
Vulkan uses `vurigami`. Include both headers and link
both targets to use them together.

A parent can use `add_subdirectory()` or FetchContent on the root. Tests register
only when top-level; examples and installation default OFF when embedded. Python
is unnecessary in an embedded library build even when the parent enables tests.
No global language standard, compiler flags or output directories are imposed.

The optional [WebGPU benchmark tools](../tools/webgpu/README.md) collect GPU
timestamps, model-shape throughput, automatic kernel choices and telemetry.
The [matched Vulkan/WebGPU comparison](../tools/vulkan/README.md) measures all
three execution paths with identical model shapes, selection and validation.
