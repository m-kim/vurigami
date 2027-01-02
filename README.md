# Vurigami

A prototype GEMM library with a shared C++17 selector and Vulkan and WebGPU
backends. Vulkan applications can [retrieve precompiled SPIR-V](backends/vulkan/README.md#retrieve-a-precompiled-kernel)
for a GEMM shape and manage their own pipelines. Both backends can also record
Stream-K work using application-owned devices, buffers and command recording objects.
Vulkan supports descriptor sets and a [buffer device address interface](backends/vulkan/README.md#buffer-device-addresses)
with Magnitude's two-address push constants.
The WebGPU backend also compiles directly from C++ to WebAssembly.

The aim is to raise the floor with a small kernel set. Vendor and device-family
kernels and profiles remain necessary. Roughly 80% of an optimized implementation
is a performance marker to measure, not a guarantee. WebGPU has its own compiler
and performance characteristics; Vulkan parity is a reference measurement.

The original NVIDIA SM75 family (10de:1f15, RTX 2060 Mobile) has 23 configurations
per orientation. Vulkan and WebGPU prefer 16×16×16 or 8×8×8 subgroup matrices
and share a portable 4×4 tile selector for devices without matrix features.
Both support column-major NN, NT, TN and TT with FP16 or BF16 inputs and
FP32 accumulation and output. All BF16, NN and TT cases use the portable path.
Any positive M, N and K can be selected within indexing and device limits,
including single-token decode and odd input strides. Aligned problems retain
the existing fast paths. A guarded portable kernel handles partial tiles in
one dispatch without scratch space or caller-side matrix padding.
See the [layout and storage contract](core/README.md#matrix-formats). See [Vulkan selection and limits](backends/vulkan/README.md)
and [WebGPU selection and limits](backends/webgpu/README.md).

The [browser benchmark site](site/README.md) runs a fixed ten-case GEMM suite
through the existing C++/Wasm library, displays local results and downloads JSON.
Its [Cloudflare Worker](site/CLOUDFLARE.md) stores opt-in runs in a dedicated D1 database. Current
kernel requirements still apply; broader vendor/family support is incremental.

## Components

| Directory | CMake target | Responsibility |
|---|---|---|
| [core](core/README.md) | `Vurigami::Core` | Catalogue, ranking and Stream-K partition/workspace calculations |
| [backends/vulkan](backends/vulkan/README.md) | `Vurigami::Vulkan` | Device discovery, SPIR-V selection, dispatch metadata and optional command recording |
| [backends/webgpu](backends/webgpu/README.md) | `Vurigami::WebGPU` | WebGPU device checks, WGSL and command recording |
| [tests](tests/README.md) | — | Shared mathematical oracles and backend conformance |
| [site](site/README.md) | `vurigami_benchmark_site` | Browser benchmark, result contract and Cloudflare API |

Both backends share Stream-K planning and the portable cost model. The Vulkan
API uses `vurigami::` and WebGPU uses `vurigami::webgpu::`. Both backends
can link into one native application.

## Build

Requires CMake 3.23+, a C++17 compiler and Ninja for presets. Tests use Python 3.9+.
A core-only build requires neither GPU SDK:

```sh
cmake --preset core
cmake --build --preset core -j 4
ctest --preset core
```

The default native build enables Vulkan. Supply Vulkan headers containing
`VK_KHR_cooperative_matrix` and a loader; shaders are embedded, so no shader
compiler or CUDA is required:

```sh
cmake --preset release
cmake --build --preset release -j 4
ctest --preset release
cmake --install build/release
```

WebGPU compiles the C++ library to WebAssembly using pinned local dependencies:

```sh
python3 tools/webgpu/bootstrap.py
source .deps/webgpu/emsdk/emsdk_env.sh
cmake --preset wasm
cmake --build --preset wasm -j 4
ctest --preset wasm
```

Optional native Dawn validation uses `python3 tools/webgpu/bootstrap.py
--native-only`, followed by the `webgpu-native` preset. The `combined` preset
builds both native backends. [Build and embedding instructions](docs/building.md)
cover options, installation, consumers and custom SDK locations.

## Tests and language ports

Versioned JSON fixtures, independent mathematical oracles and JSON Lines adapters
support automated ports to other languages. The shared core has 907 SDK-free
cases; Vulkan has 1,137 behavioral cases and WebGPU has 1,114. These suites overlap
on shared mathematics and are not counts of unique behaviors.

Opt-in GPU tests execute all 46 configurations in whole/split modes, plus dense
random and special-value cases. Each backend checks 4,966,400 final output values
across 110 numerical cases. See the [test guide](tests/README.md),
[Vulkan validation](docs/validation.md), [WebGPU validation](docs/webgpu-validation.md)
and [repository integration checks](docs/integration.md).

## Use

Installed consumers link only the components they need:

```cmake
find_package(Vurigami 0.1 CONFIG REQUIRED COMPONENTS Vulkan)
target_link_libraries(my_application PRIVATE Vurigami::Vulkan)
```

The `Vurigami` package provides `Core`, `Vulkan` and `WebGPU` components.
Omit `COMPONENTS` to load all installed backends. Both backends bring in
`Vurigami::Core` automatically.
The application owns allocation, submission, external synchronization and resource
lifetimes. The optional [pinned llama.cpp adapter](backends/vulkan/adapters/llama.cpp/README.md)
remains specific to Vulkan.

`python3 tools/library/package.py` validates standalone Vulkan source and a
relocated installed consumer, then writes archives under `results/library/`.
Build trees, local SDKs, model weights and experiment data are excluded from Git.

## License

Library additions are [MIT licensed](LICENSE). NVIDIA-derived shaders retain
[their attribution](backends/vulkan/LICENSE.NVIDIA). Historical extraction
provenance remains in each backend; those origin paths are not build dependencies.
