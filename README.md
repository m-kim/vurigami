# Vurigami

A prototype GEMM library for applications that already use Vulkan. Origami ships
matrix shaders and a small kernel selector, then records Stream-K work into the
application's command buffer using its existing device, buffers and workspace.

The aim is to raise the floor on Vulkan GEMM performance with a small kernel set.
Vendor and device-family kernels and profiles remain necessary. The roughly
80%-of-optimized performance marker is something to measure, not a guarantee.

Initial support is NVIDIA SM75 device `10de:1f15` (RTX 2060 Mobile), FP16 inputs,
FP32 accumulation/output, and aligned column-major TN/NT GEMMs. There are 23
configurations and 12 macrotiles per orientation. Other devices and unsupported
operations return explicit errors so applications can use another implementation.

## Build

Requires CMake 3.20+, a C++17 compiler, a Vulkan loader and Vulkan development
headers containing `VK_KHR_cooperative_matrix`. Shaders are embedded; normal
library builds require no shader compiler or CUDA.

```sh
cmake -S library -B build/library -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/install"
cmake --build build/library -j 4
ctest --test-dir build/library --output-on-failure
cmake --install build/library
```

CPU tests need no GPU. Run `build/library/origami_vulkan_example` explicitly on
the supported GPU for padded TN/NT, Stream-K and caller-owned buffer checks.

## Use

Set `CMAKE_PREFIX_PATH` to the installation prefix, then:

```cmake
find_package(OrigamiVulkan 0.1 CONFIG REQUIRED)
target_link_libraries(my_application PRIVATE Origami::Vulkan)
```

Attach the application's Vulkan device, prepare a GEMM plan, bind its buffer
views and record the invocation. The application owns allocation, submission,
external synchronization and resource lifetimes.

* [Library API and integration contract](library/README.md)
* [Complete caller-owned Vulkan example](library/examples/caller_owned.cpp)
* [Pinned llama.cpp adapter and graph test](library/adapters/llama.cpp/README.md)
* [Prototype validation and limitations](docs/validation.md)

The llama.cpp adapter is optional. It handles supported dense GEMMs and retains
that backend's existing paths for other operations. It is a source integration
for a pinned revision; applications can consume the library independently.

## Packaging

On Linux, `python3 tools/library/package.py` checks a standalone build and a
relocated installed consumer, then writes source and installation archives under
`results/library/`. Additional CMake settings can be passed with
`--cmake-arg=-DNAME=VALUE`. Generated archives, build trees, model weights and
experiment data are excluded from this source repository.

## License

Library additions are [MIT licensed](LICENSE). The NVIDIA-derived shaders retain
their [original MIT attribution](library/LICENSE.NVIDIA). Extraction provenance
is recorded in [library/provenance.json](library/provenance.json); historical
experiment paths there identify origins and are not build dependencies.
