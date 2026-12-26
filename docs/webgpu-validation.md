# Initial WebAssembly / WebGPU port validation

This records the standalone port before repository integration. Current combined
coverage, source locations and migration checks are in [integration validation](integration.md).
The extraction changed include paths and the WebGPU namespace while retaining
the selector calculations, profiles and shared oracle data.

Recorded on 2026-12-25, using RTX 2060 Mobile (`10de:1f15`, SM75), driver
580.196.07, Chromium 159.0.8154.58, Emscripten 4.0.23 and pinned Dawn/Emdawnwebgpu
`cb05afecc4626cabe204225664e3f01f70dbf125` / `v20261222.150506`.

| Check | Result |
|---|---|
| Native C++ WebGPU mock conformance | 1,114 cases passed |
| C++ compiled to Wasm under Node | Same 1,114 cases passed |
| C++ Wasm inside Chromium | Same 1,114 cases passed |
| Protocol/oracle unit tests | Eight passed natively and in Wasm, including large heap transport |
| Native physical WebGPU matrices | 110 numerical cases passed, all 46 configurations |
| Browser C++ Wasm / physical WebGPU | 110 numerical cases passed, all 46 configurations |
| GPU repetitions/output checks | Two executions per case; 4,966,400 final values checked per suite |
| Public selector C++ browser demo | Four TN/NT operations passed, including two long-K split cases |
| GPU buffer integrity | Guards, output padding and input immutability passed |
| Native ASan / UBSan / leak detection | Passed |
| Measured production `.cpp` lines | 238/238 executed (100%); 653/878 gcov branches (74.37%) |
| Semantic mutations | All ten deliberate bugs detected |
| Installed native consumer | Built, linked and ran |
| Installed Wasm consumer | Built, linked with pinned bindings and ran under Node |
| Selector/oracle origin integrity | Twelve model/profile/layout and numerical-oracle files unchanged |
| Default native/browser capability gate | Explicit unsupported-device result without the FP16 workaround |

The Wasm suite explicitly expects unsupported for its two concurrency operations;
the default WebAssembly build has no pthreads. The native suite runs those cases
with eight real threads. No concurrency test is silently replaced with serial work.

GPU validation used the experimental subgroup-matrix feature and an explicitly
enabled, process-local `vulkan_enable_f16_on_nvidia` override. This driver is below
the pinned Dawn FP16 gate. Browser tests use a new temporary Chromium profile,
loopback-only HTTP/WebDriver services and process-specific flags. They do not
modify ordinary browser profiles or system drivers/settings. Without that override,
both native and browser probes report unsupported; no scalar/BF16 substitute runs.
See the [pinned Dawn feature gate](https://github.com/google/dawn/blob/cb05afecc4626cabe204225664e3f01f70dbf125/src/dawn/native/vulkan/PhysicalDeviceVk.cpp)
and [Emdawnwebgpu's C++/Wasm binding documentation](https://dawn.googlesource.com/dawn/+/refs/heads/main/src/emdawnwebgpu/pkg/README.md).

The browser's privacy-limited adapter IDs are zero. Its use of the transferred
SM75 profile is therefore explicit and marked extrapolated. The physical test
process selects the NVIDIA adapter through process environment/backend settings;
this is not evidence of another vendor/family implementation. No full-model
inference, upstream llama.cpp integration, browser-wide support, profile retuning
or native/peak performance equivalence is claimed. This port covers the GEMM
library, its selector, command recording, build/package interface and test harness.

The unchanged numerical corpus includes finite dense random and exact structured
inputs, zero, maximum FP16 finite values, NaN, positive infinity and subnormals.
The observed NaN/Inf results are not a portable WGSL guarantee. Finite tolerances
permit subnormal flushing. Output is poisoned before each repetition; scratch is
reused; comparisons inspect the final repetition. Coverage is for three production
`.cpp` files, excluding header/shader/runtime code. Compact source lines and
compiler-generated exception edges limit what the line/branch percentages imply.
Simulated failures do not reproduce arbitrary real GPU/driver-loss behavior.

The tests exposed actual porting differences: Vulkan's 4-byte unused scratch
binding is insufficient for WGSL matrix stores, WebGPU forbids writable buffer
aliases, large Wasm JSON requests must use heap transfers, and producer/reduction
ordering uses distinct compute passes. These are checked through the adapted
WebGPU contract rather than synthetic Vulkan traces.

Local machine-readable reports, logs, source hashes and compiled artifact hashes
are under `results/port/`. GitHub workflows define native/Wasm CPU checks and a
manual physical browser GPU job; they have not run remotely in this session.
