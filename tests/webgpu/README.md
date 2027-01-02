# Portable C++ / WebAssembly conformance

The math/storage/partition oracles, all 20 selector snapshots and numerical input
protocol are shared with the Vulkan tests under `tests/conformance` and
`tests/fixtures`. Both backends link the same `Vurigami::Core` sources. The Vulkan
API fixture remains at `tests/fixtures/api-v1.json`; the WebGPU-specific fixture
is `tests/webgpu/fixtures/api-v1.json`. The backend adapters observe their actual
API calls and retain distinct resource/synchronization checks.

## Run

```sh
source .deps/webgpu/emsdk/emsdk_env.sh
cmake --preset wasm
cmake --build --preset wasm -j 4
ctest --preset wasm
```

This runs 1,114 C++ WebAssembly cases under Node plus eight wire/oracle unit tests.
Two concurrency requests explicitly expect `unsupported_operation` because this
Wasm build has no pthreads. Native C++ runs those requests with eight threads.
There is no silent skip or sequential replacement of a concurrency test.

```sh
python3 tools/webgpu/bootstrap.py --native-only
cmake --preset webgpu-native
cmake --build --preset webgpu-native -j 4
ctest --preset webgpu-native
```

The WebGPU test double observes actual C++ calls. It checks immutable bind groups,
uniform contents, operand reversal, resource ownership, dispatch geometry and
producer/reduction pass order. It does not execute WGSL. Native and Wasm adapters
share the same fixture runner, wire format and independent oracles.

## Browser and GPU

```sh
python3 tools/webgpu/browser_tests.py --build build/wasm \
  --allow-nvidia-f16-workaround --report results/browser.json
```

This runs the C++ Wasm contract, four selector smoke tests and the active
family's numerical checks. The matrix path forces all 46 configurations in
whole and split modes. The portable path uses public selection for all 18
tile/orientation combinations, long-K cases with and without workspace, and
the 192×32×576 case in both layouts. Two additional checks require a workgroup
to cross from a nonzero tile to a zero tile without carrying over its sum.
It checks all 668,160 output values, guards, padding and unchanged inputs.

`--cpu-only` runs browser Wasm conformance without a GPU. `--smoke-only` runs
feature discovery and the four selector checks. On macOS pass the installed
Chrome and matching ChromeDriver binaries via `--chrome` and `--chromedriver`.
The macOS runner uses default WebGPU features. The optional
FP16 workaround is explicit and process-local; the runner never reuses your daily
browser profile. Native GPU tests use the same numerical corpus:

```sh
cmake --preset webgpu-gpu
cmake --build --preset webgpu-gpu -j 4
VURIGAMI_ALLOW_NVIDIA_F16_WORKAROUND=1 ctest --preset webgpu-gpu
```

The override is specific to the recorded driver. The native GPU runner queries
the active device to choose the cooperative or portable shader catalogue.
NaN/infinity behavior in WGSL is not a portable guarantee even when observed to
match on this device. Finite tolerance and permitted subnormal flushing remain in
`fixtures/numerics-v1.json`. These are correctness tests, not speed gates.

## Export/replay, coverage and mutations

```sh
python3 tests/webgpu/conformance/run.py --export-requests build/requests.jsonl
build/webgpu-native/tests/webgpu/vurigami_webgpu_test_adapter < build/requests.jsonl > build/responses.jsonl
python3 tests/webgpu/conformance/run.py --responses build/responses.jsonl
```

Pass `--wasm` when exporting/verifying the single-thread Wasm expectation. The
Node JSONL adapter is `tools/wasm_adapter.cjs`; it transfers large strings through
Wasm heap memory, preserving exact 64-bit JSON integers and avoiding stack copies.

```sh
cmake --preset webgpu-coverage
cmake --build --preset webgpu-coverage -j 4
ctest --preset webgpu-coverage
python3 tests/scripts/coverage.py --build build/webgpu-coverage --report results/coverage.json
python3 tests/scripts/mutations.py --backend webgpu --report results/mutations.json
cmake --preset webgpu-sanitizers
cmake --build --preset webgpu-sanitizers -j 4
ctest --preset webgpu-sanitizers
```

Coverage measures production `.cpp` files, not WGSL or header code. Mutation tests
inject ten semantic bugs into temporary copies; they must all be detected. Native
sanitizers cover address/undefined behavior and leaks. These checks complement
physical GPU/browser execution rather than prove new-device portability.
