# Vurigami

A prototype GEMM library with a shared C++17 selector and Vulkan and WebGPU
backends. Applications supply their GPU device, buffers, workspace and command
recording objects; Vurigami selects a configuration and records Stream-K work.
The WebGPU backend also compiles directly from C++ to WebAssembly.

The aim is to raise the floor with a small kernel set. Vendor and device-family
kernels and profiles remain necessary. Roughly 80% of an optimized implementation
is a performance marker to measure, not a guarantee. The WebGPU shaders have
simpler staging than the Vulkan shaders; equal performance is not established.

Initial support is NVIDIA SM75 (`10de:1f15`, RTX 2060 Mobile), FP16 inputs, FP32
accumulation/output, and aligned column-major TN/NT GEMMs. There are 23
configurations and 12 macrotiles per orientation. Unsupported operations return
explicit errors. WebGPU requires experimental subgroup matrices and explicit
opt-in when adapter identity is unavailable or unvalidated.

## Components

| Directory | CMake target | Responsibility |
|---|---|---|
| [core](core/README.md) | `Origami::Core` | Catalogue, ranking and Stream-K partition/workspace calculations |
| [backends/vulkan](backends/vulkan/README.md) | `Origami::Vulkan` | Vulkan device checks, embedded SPIR-V and command recording |
| [backends/webgpu](backends/webgpu/README.md) | `Origami::WebGPU` | WebGPU device checks, WGSL and command recording |
| [tests](tests/README.md) | — | Shared mathematical oracles and backend conformance |

One repository, one selector implementation and one shared numerical corpus.
The Vulkan API retains `origami::`; WebGPU uses `origami::webgpu::`, allowing both
backends to link into one native application.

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
find_package(OrigamiVulkan 0.1 CONFIG REQUIRED)
target_link_libraries(my_application PRIVATE Origami::Vulkan)
```

Use `OrigamiCore` / `Origami::Core` or `OrigamiWebGPU` / `Origami::WebGPU` for the
other components. Backend packages resolve their core dependency automatically.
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
