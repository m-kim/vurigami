# Vurigami conformance tests

The tests define behavior outside the C++ implementation. Versioned JSON fixtures,
a JSON Lines adapter protocol and independent Python mathematical oracles are the
contract for a future Rust or other language implementation. Python 3.9+ is a test
dependency only; the installed library has no Python dependency.

The browser benchmark adds [site tests](../site/README.md#tests) under `tests/site/`.
Its versioned JSON fixtures define timing/result acceptance independently of
JavaScript. Node tests exercise the shared contract and real SQLite queries;
an opt-in Chromium test executes the packaged C++ Wasm, downloads results and
checks stop, hidden-tab and unsupported-device behavior. These tests do not add
Node or Cloudflare dependencies to the core library or its existing CTest suites.

## Run on a machine without a GPU

```sh
cmake --preset debug
cmake --build --preset debug -j 4
ctest --preset debug
```

Install Vulkan development headers and the loader first. No physical GPU, shader
compiler, model download or external Python package is needed. Run from the
repository root; presets require Ninja. The maintained root build uses `core/`, `backends/vulkan/` and `backends/webgpu/`,
`tests/` and `cmake/` independently of the historical experiment sources.
`BUILD_TESTING=OFF` removes the test/Python dependency for consumers.
See [build options](../docs/building.md) for other generators and embedding.

The CPU suite contains 1,137 cases: 195 reviewed API/failure fixtures, 20 pinned
selector snapshots and 922 generated checks with a fixed seed and exhaustive small
partition boundaries. It exercises the actual library against a Vulkan test double:

* Device/feature eligibility, unsupported shapes and layouts, index/descriptor
  limits, buffer extents, offsets and writable aliasing.
* All 46 configurations, selection with warm/cold cache and workspace budgets,
  Stream-K interval coverage, partial counts, slot bounds and public TN/NT axes.
* Actual recorded descriptors, specialization constants, full subgroup requests,
  push constants, grids and compute/reduction barrier order.
* Immutable bindings, repeated recording, owner release, concurrent preparation,
  pipeline cache reuse, allocation failures and resource cleanup.

Seven additional unit tests check hand-computed mathematical examples and the
adapter's wire boundary. The original public empty-object contract test remains.
The mock does not execute shaders or establish GPU synchronization correctness.

`vurigami_kernel_selection` also checks both BDA matrix sizes, address validation,
the 96-byte argument block, and descriptor-free command recording. With
`VURIGAMI_GPU_TESTS=ON`, `vulkan_bda_formats` runs the numerical suite using
GPU addresses and skips devices without `bufferDeviceAddress`.

## Port to another language

Implement the [version 1 protocol](PROTOCOL.md) in an executable that reads one
JSON request per line and writes one JSON response per line. Then run the same
fixtures and oracles without importing the C++ implementation:

```sh
python3 tests/conformance/run.py --adapter /path/to/rust-adapter \
  --report build/rust-conformance.json
python3 tests/conformance/test_protocol.py /path/to/rust-adapter
```

For an implementation running in a separate build system or on another machine:

```sh
python3 tests/conformance/run.py --export-requests build/requests.jsonl
/path/to/rust-adapter < build/requests.jsonl > build/responses.jsonl
python3 tests/conformance/run.py --responses build/responses.jsonl \
  --report build/replayed-conformance.json
```

Preserve integer arithmetic exactly, especially 64-bit buffer offsets. Request IDs
match responses; result object key order is irrelevant. Vulkan handles are stable
test tokens, not pointers to copy into another language. An adapter should call
the port's real API and provide the same normalized observations through its test
backend. Returning captured answers defeats the purpose of conformance.

The independent oracles specify storage and work partitioning. The 20 selector
snapshots pin the current SM75 profile, including NT's unfitted coefficients;
they do not prove optimal performance. Intentional selector changes should update
the profile label and reviewed snapshots, while keeping mathematical and API
invariants intact. Do not regenerate expected results silently during a test run.

## Execute the actual shaders

Vulkan GPU tests are opt-in and require a [Vulkan 1.2 compute device](../backends/vulkan/README.md).
Install the Khronos validation layer for the validation run:

```sh
cmake -S . -B build/gpu-tests -DCMAKE_BUILD_TYPE=Release \
  -DVURIGAMI_GPU_TESTS=ON
cmake --build build/gpu-tests -j 4
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation VK_LAYER_VALIDATE_SYNC=1 \
  ctest --test-dir build/gpu-tests -L gpu --output-on-failure
```

For the portable 4×4 path the adapter runs 56 cases across 18 configurations,
including TN and NT tile crossings, and checks 231,424 output elements.
For cooperative matrices the adapter executes all 46 GEMM configurations in whole-tile
and split-tile modes, including the shared reduction shader. Dense random inputs
and special values bring the suite to 110 cases, each executed twice. It checks
4,966,400 final output elements, input immutability, allocation guards and padded
output rows. Output is poisoned before each execution; workspace is reused.
The second execution's output is compared against the reference. A separate public
API GPU test exercises 12 operations with 24 independent bindings.

The GPU adapter also speaks JSON Lines, so a port can run
`python3 tests/conformance/gpu.py --vulkan --adapter /path/to/gpu-adapter` against
the same numerical contract. Raw FP16 input and FP32 output bit patterns keep
NaNs/infinities representable without nonstandard JSON numbers. See
[numerics-v1.json](fixtures/numerics-v1.json) for tolerances. The finite tolerance
permits subnormal flushing; this is not a promise of strict denormal preservation.
Structured inputs use an exact factored reference; dense cases use a separate
scalar FP16-to-double oracle. These are correctness tests, not performance gates.

## Measure the tests themselves

```sh
cmake -S . -B build/coverage -DCMAKE_BUILD_TYPE=Debug -DVURIGAMI_ENABLE_COVERAGE=ON
cmake --build build/coverage -j 4
ctest --test-dir build/coverage --output-on-failure
python3 tests/scripts/coverage.py --build build/coverage \
  --minimum-lines 95 --report build/coverage/coverage.json
python3 tests/scripts/mutations.py --report build/mutations.json

cmake -S . -B build/sanitizers -DCMAKE_BUILD_TYPE=Debug -DVURIGAMI_ENABLE_SANITIZERS=ON
cmake --build build/sanitizers -j 4
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir build/sanitizers --output-on-failure
```

Coverage currently requires GCC/gcov. The mutation runner accepts repeated
`--cmake-arg=-DNAME=VALUE` settings for custom Vulkan SDK paths. It makes temporary
source copies and introduces eight independent semantic bugs: workspace budget,
operand bindings, output aliasing, omitted reduction, subgroup flag, dimensions,
descriptor lifetime and Stream-K partition boundary. All eight must fail the
conformance suite. The working source is never mutated.

The recorded local run covered 263/264 executable production C++ lines (99.62%)
and 646/844 gcov branches (76.54%) in a fresh run. Branch counts include compiler-generated
exception paths. The uncovered line handles allocation failure during cache map
insertion. Line coverage does not cover GLSL; physical GPU tests cover the shipped
embedded shader configurations. Simulated Vulkan failures do not reproduce every
real driver/device-loss behavior.

Repository CI runs Debug/Release, installed-consumer, sanitizers, coverage and
mutation checks. A separate manual workflow targets an explicitly labeled SM75
self-hosted runner for GPU validation. A green CPU build alone says nothing about
new vendors or device families; add their physical GPU runs with their profiles.

## Shared repository

`cmake --preset core` runs 907 SDK-independent catalogue, ranking and partition
cases. The WebGPU [backend contract](webgpu/README.md) adds 1,114 native/Wasm
cases. Both suites use `conformance/spec.py`, `conformance/fixtures.py`,
`conformance/gpu.py`, `fixtures/selector-v1.json` and `fixtures/numerics-v1.json`
from this directory; those files are not copied into either backend.

`cmake --preset combined` builds and tests both native backends. The installed
consumer at `tests/combined` exercises both APIs in one process. The installed
core consumer at `tests/core/consumer` requires neither GPU SDK.

## Matrix format checks

`vurigami_core_formats` checks catalogues, scores, extents and invalid layouts
without a GPU SDK. Enable `VURIGAMI_GPU_TESTS` for Vulkan or
`VURIGAMI_WEBGPU_GPU_TESTS` for native Dawn. With the corresponding backends
built, run `ctest --test-dir build -R '_formats$' --output-on-failure`.
The GPU cases use padded storage, non-square shapes, distinct values for each
operand and BF16 exponents beyond the FP16 range. They check every output.
With `VURIGAMI_BUILD_BENCHMARKS=ON`, the same filter includes short tests of
the synthetic input generator, error checking and timestamp units. Those
cases need the benchmark tools' own timing and buffer capabilities.

Both native benchmark tools accept a JSON line such as

```json
{"op":"benchmark","problem":{"m":192,"n":32,"k":576,"orientation":"TT","input_type":"BF16"},"samples":3}
```

The GPU test adapters accept `use_selector: true`, explicit `lda`, `ldb`,
`ldc` and either `a_bf16_bits` and `b_bf16_bits` or the original
`a_f16_bits` and `b_f16_bits`. See [the test client](scripts/check_selector_formats.py).
The forced-kernel protocol keeps the original FP16 TN and NT catalogue.
For native Dawn tests on other adapters, set `VURIGAMI_ALLOW_ANY_ADAPTER=1`.
