# WebGPU build and integration

Vurigami's WebGPU backend uses the same shared C++ core in native and WebAssembly
builds. WGSL is embedded at CMake configuration; edits trigger regeneration. The
WebAssembly library is compiled directly from C++; JavaScript supplies transport
and generated API bindings.

## WebAssembly

```sh
python3 tools/webgpu/bootstrap.py
source .deps/webgpu/emsdk/emsdk_env.sh
cmake --preset wasm
cmake --build --preset wasm -j 4
ctest --preset wasm
```

The bootstrap installs pinned Emscripten 4.0.23 and checksum-verified Emdawnwebgpu
under `.deps/webgpu/`. Versions and hashes live in
[the dependency lock](../tools/webgpu/dependencies.json). System packages and shell
startup files are untouched. Wasm CPU tests run in Node; the browser harness at
`build/wasm/index.html` additionally executes real WebGPU kernels.

```sh
python3 tools/webgpu/serve_demo.py --allow-nvidia-f16-workaround
python3 tools/webgpu/browser_tests.py --build build/wasm \
  --allow-nvidia-f16-workaround --report results/browser.json
```

The FP16 override is process-local and needed on the recorded NVIDIA driver;
it is not a general requirement. The matrix path requires experimental browser
features. Missing capabilities return an explicit unsupported-device result.
Without the override, `--smoke-only --expect-unsupported` verifies that gate on the
recorded driver. The example uses Asyncify for initialization/readback; the library
records commands without submission or waits. No pthreads are required. The browser example also works with `BUILD_TESTING=OFF`;
its optional CPU conformance module is omitted in that configuration.

A custom toolchain can use `emcmake cmake -S . -B build/custom-wasm` with
`-DEMDAWNWEBGPU_PORT=/path/to/emdawnwebgpu_pkg/emdawnwebgpu.port.py`. Native and
Wasm outputs need separate build trees.

## Native Dawn and installed packages

```sh
python3 tools/webgpu/bootstrap.py --native-only
cmake --preset webgpu-native
cmake --build --preset webgpu-native -j 4
ctest --preset webgpu-native
cmake --install build/webgpu-native
cmake -S tests/webgpu/consumer -B build/webgpu-consumer \
  -DCMAKE_PREFIX_PATH="$PWD/build/install/webgpu-native" \
  -DDawn_DIR="$PWD/.deps/webgpu/dawn/lib64/cmake/Dawn"
cmake --build build/webgpu-consumer -j 4
```

Use `--native` during bootstrap to install both toolchains. Override `Dawn_DIR`
for another compatible SDK. `webgpu-coverage`, `webgpu-sanitizers` and `webgpu-gpu`
provide instrumentation and optional physical GPU checks. The `combined` preset
builds Vulkan and WebGPU in one native tree.

Consumers use `find_package(OrigamiWebGPU 0.1 CONFIG REQUIRED)` and link
`Origami::WebGPU`; `Origami::Core` resolves transitively. The WebGPU API is in
`origami::webgpu`, so it can coexist with Vulkan in one process.

Installed Emscripten consumers must set `EMDAWNWEBGPU_PORT` to the same pinned
bindings package. Set `OrigamiWebGPU_DIR` and `OrigamiCore_DIR` explicitly if
Emscripten's package search rules exclude the installation prefix. Build-machine
port paths are excluded from the installed target. JavaScript bindings participate
in the application's final link and are not embedded in the static archive.

See [the API contract](../backends/webgpu/README.md),
[portable tests](../tests/webgpu/README.md) and [validation](webgpu-validation.md).
