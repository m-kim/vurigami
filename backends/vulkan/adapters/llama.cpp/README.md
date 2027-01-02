# llama.cpp Vulkan adapter

This prototype integrates the installed Vurigami library into the actual
`ggml-vulkan` backend at pinned llama.cpp revision
`ec7f3ac9ab33e46b136eb5ab6a76c4d81f57c7f1`. It creates an isolated source copy,
leaving the historical checkout and experiment freezes unchanged. It is a source
integration for that revision, not an LM Studio runtime installation or an
upstreamed patch. Current upstream llama.cpp has a different integration surface.

Build and install [the library](../../README.md) first, then:

```sh
git clone --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp.git third_party/llama.cpp
git -C third_party/llama.cpp checkout ec7f3ac9ab33e46b136eb5ab6a76c4d81f57c7f1
python3 backends/vulkan/adapters/llama.cpp/apply.py \
  --source third_party/llama.cpp --output build/llama-vurigami-src
cmake -S build/llama-vurigami-src -B build/llama-vurigami \
  -DGGML_VULKAN=ON -DGGML_VULKAN_VURIGAMI=ON \
  -DCMAKE_PREFIX_PATH="$PWD/build/library-install" \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_SERVER=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build/llama-vurigami --target vurigami_ggml_graph_test llama-cli -j 4
GGML_VK_DISABLE_COOPMAT2=1 GGML_VK_VURIGAMI=1 GGML_VK_VURIGAMI_TRACE=1 \
  build/llama-vurigami/bin/vurigami_ggml_graph_test
```

The library itself needs no shader compiler. Building this historical llama.cpp
backend still requires `glslc` for its own fallback shader collection. Put it on
PATH or set both `Vulkan_GLSLC_EXECUTABLE` and `GLSLC_EXECUTABLE` to its path.
The historical source also needed `-DCMAKE_CXX_FLAGS='-include cstdint'` on the
tested GCC 15 host. Set CMake's Vulkan include/library paths if needed for a
custom SDK installation.

Enable `GGML_VK_VURIGAMI=1` when running the patched binary. Without it, the
existing backend handles all operations. Optional `GGML_VK_VURIGAMI_TRACE=1`
prints each actual Vurigami dispatch, selected configuration, grid, split count
and whether the activation input was converted from FP32. Use the same
environment with `llama-cli` for complete-model smoke runs.

Use `GGML_VK_DISABLE_COOPMAT2=1` with this pinned historical backend. Its optional
NV cooperative-matrix-2 shader path triggers Vulkan validation errors on the
current driver/toolchain: it compiles SPIR-V 1.6 for an instance declaring Vulkan
1.2, uses LocalSizeId without maintenance4, and has cooperative-matrix feature/
shape validation errors. The recorded integration checks use its KHR matrix
path for both the Vurigami-enabled run and the native fallback reference. The
standalone Vurigami library uses KHR matrix operations throughout.

## Supported integration path

The adapter accepts ordinary contiguous, non-batched, two-dimensional dense
matmuls with FP16 weights, FP16 or FP32 activations, and FP32 output, when the
attached family has a legal Vurigami plan. Tensor offsets must satisfy Vulkan
storage-buffer alignment. Shape tails and decode GEMVs can use guarded GEMM
when each input buffer includes its final packed 32-bit word. Host-mapped/UMA
tensors, quantized weights and unsupported operations retain the existing implementation.

For FP32 activations, the adapter records llama.cpp's existing GPU FP32-to-FP16
conversion into its preallocated activation scratch before Vurigami. This rounds
activations to FP16, while accumulation/output remain FP32; it does not provide
an FP32-input numerical contract. FP16 weight tensors are consumed in place.

The backend's dry-run preallocation pass prepares and caches plans, grows its
existing workspace buffers, and requests conversion descriptors. Actual execution
binds the application's VkBuffers, records on the current command buffer, and
retains independent Vurigami invocations until the backend's final graph fence
has completed. Graph cleanup releases descriptors; shape plans and pipelines
remain reusable. Existing graph barriers order workspace reuse and consumers.
The library adds no per-GEMM submission or wait. Invocation descriptor allocation
currently occurs during graph recording in this adapter; stable applications can
cache bindings separately to remove that allocation from repeated recording.

`vurigami_ggml_graph_test` checks six graph cases three times each, covering direct
dense and split Stream-K, both activation types, a partial tile shape and decode.
Each graph consumes GEMM output in a scale operation and checks NaN-poisoned
results against a CPU reference. Converted activations are compared at FP16
precision. The adapter preserves the native fallback shader catalog and its
startup compilation; this initial integration does not reduce that catalog.

The copy includes `vurigami-vulkan.patch` and provenance identifying the base and
patched source. [vurigami_adapter.inc](vurigami_adapter.inc) contains the integration
body; [apply.py](apply.py) adds the device, preallocation, recording and cleanup
hooks. The source pin and exact patch anchors are checked before use.
