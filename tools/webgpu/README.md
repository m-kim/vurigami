# WebGPU model GEMM statistics

For a fresh comparison against the production direct Vulkan backend, see
[the matched Vulkan/WebGPU benchmark](../vulkan/README.md). The same runner now
supports `--engine vulkan`; `compare_vulkan.py` validates all three engines and
reports throughput relative to direct Vulkan. Native Dawn is a separate WebGPU
execution environment and should not be labeled as the direct Vulkan backend.

[WebGPU performance notes](../../docs/webgpu-performance.md) describe packed
vector staging, generated matrix fragments and the 80% median-throughput gate.

The optional `vurigami_webgpu_bench` target uses the public C++ WebGPU library in
native Dawn or WebAssembly/Chromium. It measures isolated model-shaped GEMMs,
with synthetic FP16 inputs and FP32 accumulation/output. The existing core,
profiles, shaders and automatic selections are unchanged.

From the repository root, after installing the pinned dependencies:

```sh
cmake --preset webgpu-native -DVURIGAMI_BUILD_BENCHMARKS=ON
cmake --build --preset webgpu-native --target vurigami_webgpu_bench -j 4
source .deps/webgpu/emsdk/emsdk_env.sh
cmake --preset wasm -DVURIGAMI_BUILD_BENCHMARKS=ON
cmake --build --preset wasm --target vurigami_webgpu_bench -j 4
python3 tools/webgpu/model_bench.py --engine browser --output results/webgpu-models/browser
python3 tools/webgpu/model_bench.py --engine dawn --output results/webgpu-models/dawn
python3 tools/webgpu/report_models.py --results results/webgpu-models
```

A full run requires the local, previously collected `workloads/` model corpora.
No checkpoint is loaded and no network/model download occurs during measurement.
Output directories must be new. Results include source/input/binary hashes,
per-case raw timestamps and samples, correctness results, selected kernels,
workspace, GPU telemetry, model membership weights and explicit source exclusions.
The report independently checks hashes, sample statistics, geometry and selection
agreement before generating per-model/token-batch/orientation aggregates.

A standalone smoke needs no model corpora:

```sh
python3 tools/webgpu/model_bench.py --engine browser --smoke --samples 3 \
  --output results/webgpu-bench-smoke
```

The smoke covers both orientations, whole/split scheduling, and a larger GEMM.
The browser runner uses separate temporary Chromium profiles and a loopback
server. Native Dawn and browser runs use the previously documented process-local
NVIDIA FP16 override for this driver; no GPU clocks, power limits or system
configuration are changed. Matching Chromium/ChromeDriver defaults currently use
this workstation's snap installation paths.

The benchmark enables timestamp queries and adapter-supported buffer/binding
limits up to 2 GiB per buffer. A single operand/workspace bank is capped at
3.5 GiB. Initialization runs on the GPU to avoid a multi-gigabyte Wasm host heap.
A rank-two binary input pattern permits independent CPU double-precision dot
product checks at 2,048 output positions, with all buffer guards checked before
and after timing. These are sampled checks; the separate conformance suite tests
full outputs for all shader configurations.

Timing uses the first marker pass **beginning** and final marker pass **end**,
with four explicit query indices. Every repeated producer/reduction pass is
inside the interval. The two marker passes' overhead is retained and amortized;
empty windows and all four raw ticks are saved. Seven measured batches target
20 ms each, capped at 4,096 repetitions. Timestamp quantization and per-case
variation remain in the artifacts. Preparation, allocation, initialization,
correctness checks and readback are outside GPU timing. Host batch timings are
saved separately and include encoding, submission, mapping and callback polling.

Native Dawn is a WebGPU execution environment, not a CUDA optimized reference.
These statistics do not establish a percentage of physical peak, full-model
inference latency, BF16/quantized performance or cross-device portability.

For duration-controlled reruns, `--case-list` selects saved case IDs and
`--minimum-total-us 500000` requires at least 0.5 seconds of measured GPU time
per case. Set `--target-us 71429 --samples 7 --max-repetitions 65536` to split
that budget across seven or more batches. Additional batches run until the
actual timestamp sum reaches the minimum; calibration and host gaps do not
count. `report_small_gemms.py` compares medians, parity and variation with the
previous full suite while checking that production code and selections match.
