# Direct Vulkan / WebGPU model comparison

`vurigami_vulkan_bench` calls the production `Vurigami::Vulkan` API with the same
FP16 inputs, CPU sample oracle, guards, automatic selection, workspace budget and
seven-batch protocol as `vurigami_webgpu_bench`. Both include all Stream-K producer
and reduction work. It allocates device-local operands and initializes them on
the GPU, avoiding large host allocations or upload timing.

The optional benchmark requires `glslc` to compile its initialization shader.
Production GEMM shaders remain the existing embedded SPIR-V. CMake searches PATH
and the local `.deps/llama-vulkan-toolchain/usr/bin`; an external compiler can be
selected with `-DVURIGAMI_BENCH_GLSLC=/path/to/glslc`.

Build all three paths using the pinned local SDKs:

```sh
cmake --preset combined -DVURIGAMI_BUILD_BENCHMARKS=ON
cmake --build --preset combined --target vurigami_vulkan_bench -j 4
cmake --preset webgpu-native -DVURIGAMI_BUILD_BENCHMARKS=ON
cmake --build --preset webgpu-native --target vurigami_webgpu_bench -j 4
source .deps/webgpu/emsdk/emsdk_env.sh
cmake --preset wasm -DVURIGAMI_BUILD_BENCHMARKS=ON
cmake --build --preset wasm --target vurigami_webgpu_bench -j 4
```

For a standalone smoke, without model corpora:

```sh
python3 tools/webgpu/model_bench.py --engine vulkan --smoke --samples 3 \
  --output results/new-vulkan-smoke
python3 tools/webgpu/verify_bench_smoke.py results/new-vulkan-smoke
```

Run the full comparison sequentially on an otherwise idle GPU. The local
`workloads/` corpora must be present; no model weights are downloaded or loaded.
Every output directory must be new. The runner freezes source/input/binary hashes
and refuses to finish if a measured source or input changes during the run.

```sh
python3 tools/webgpu/model_bench.py --engine vulkan --output results/new-comparison/vulkan
python3 tools/webgpu/model_bench.py --engine browser --output results/new-comparison/browser
python3 tools/webgpu/model_bench.py --engine dawn --output results/new-comparison/dawn
python3 tools/webgpu/compare_vulkan.py --results results/new-comparison
```

Native binaries can be overridden with `--adapter`, and the browser build with
`--build`. The Vulkan default binary is under `build/combined/tools/vulkan/`.
The Vulkan timing harness currently requires 64-bit compute timestamps with
`timestampPeriod=1 ns`; other timestamp representations fail explicitly.

Vulkan timestamps run from TOP_OF_PIPE to BOTTOM_OF_PIPE. Explicit memory
dependencies serialize storage read/write hazards between repeated invocations.
WebGPU timestamps run from the first marker pass beginning to the final marker
pass end; WebGPU manages pass dependencies. Neither subtracts marker overhead.
Every raw four-timestamp tuple, repetition count, seven batch samples, host batch
time and empty interval is saved. Host timing uses different waiting mechanisms
between APIs and is excluded from throughput ratios.

The report validates all 1,044 cases, exact request/membership/input/source
agreement, timing arithmetic, sampled outputs, guards and selection identity. It
generates per-shape and model-weighted CSVs, orientation summaries, 80% target
coverage, raw-sample spread, telemetry summaries, and a hashed source/input
snapshot. A selection difference is reported explicitly rather than concealed.

This is a comparison between current Vurigami implementations. Vulkan uses
GLSL/SPIR-V and WebGPU uses generated WGSL. Both use packed vector loads,
register prefetch and fixed matrix operations; see the
[WebGPU implementation and target](../../docs/webgpu-performance.md).
Their shared selector does not make the compiler paths identical. A gap cannot
by itself be attributed to WebGPU API overhead. Vulkan
is also a prototype, so reaching 80% of its throughput is a different metric
from reaching 80% of an optimized native library.
