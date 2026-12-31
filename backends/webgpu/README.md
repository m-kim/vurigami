# C++ WebGPU API

Include `<origami/webgpu.hpp>` and link `Origami::WebGPU`. The same C++ source is
compiled natively against Dawn and to WebAssembly through Emdawnwebgpu. No Vulkan
header, Vulkan command buffer or Vulkan SPIR-V is part of this port.

`query(adapter)` checks experimental subgroup-matrix support, FP16, fixed 32-lane
subgroups and the required matrix configuration. Create a device with
`ShaderF16`, `Subgroups` and `ChromiumExperimentalSubgroupMatrix` enabled. Request
sufficient limits at device creation: WebGPU's default limits can exclude larger
configurations even when the adapter supports them. The example requests the
adapter's supported shared-memory and workgroup limits; the tested device exposes
49,152 bytes and 1,024 invocations. All 46 configurations passed on that device.

Attach the adapter/device after creation. `Context` borrows both; keep them alive
for all dependent plans, invocations and queued work. The known `10de:1f15` family
uses the transferred SM75 profile. Unknown/browser-redacted IDs require
`AttachInfo.allow_extrapolated_profile=true` and plans are marked extrapolated.
NT retains its pre-existing extrapolated profile flag in every case.

`prepare()` validates geometry, indexing, leading dimensions, enabled device
limits and workspace budgets, ranks legal Stream-K candidates, and caches their
WGSL pipelines. It does not benchmark or retune. Reuse plans and invocations.
Preparation is serialized for pipeline-cache access in native builds. The default
WebAssembly build is single-threaded and does not claim pthread support.

`bind()` checks the actual buffer's STORAGE usage and physical size in addition
to view extents, offsets and writable aliases. It creates an immutable bind group
and a 64-byte uniform buffer initialized with mapped-at-creation storage. It
uploads no operand data and requires no queue. Different invocations have distinct
parameters/bindings. Zero-workspace plans use an internal, separate 1 KiB unused
scratch buffer: WebGPU forbids writable C/scratch aliases, and matrix operations
impose a minimum binding size even when the scratch branch is unused.

`record(command_encoder)` emits a producer compute pass and, when needed, a
second reduction pass. WebGPU supplies their storage dependency at the pass
boundary; there is no Vulkan barrier or push-constant emulation. The method
allocates no buffers/bind groups, does not submit or wait, and cannot be called
inside an already open pass. The application owns encoder/submission lifetime,
external operation ordering and writable workspace reuse. Retain the invocation,
tensors and device until execution completes; do not destroy borrowed buffers.

## Numerical/layout contract

* C = op(A) * op(B), alpha=1, beta=0; FP16 A/B and FP32 accumulation/output.
* BLAS column-major public M/N/K and element strides.
* TN: A[q + row*lda], B[q + col*ldb]. NT: A[row + q*lda], B[col + q*ldb].
* C[row + col*ldc]. Leading-dimension padding is supported.
* Extents require complete physical stride rectangles, including final padding:
  TN A=2*M*lda, B=2*N*ldb; NT A=2*K*lda, B=2*K*ldb; C=4*N*ldc bytes.
* Full aligned tiles only, bounded by 32-bit shader indexing and enabled storage
  binding/dispatch limits. Tail tiles, GEMV/decode, BF16, quantization, batching,
  arbitrary alpha/beta and fused epilogues remain outside this prototype.

Statuses separate invalid arguments, unsupported devices/operations and immediate
WebGPU creation/status failures. WebGPU validation and device loss can arrive
asynchronously; the application must handle its WebGPU callbacks/error scopes.
`prepare()` is synchronous host API construction, not a device-completion fence.
The example captures uncaught WebGPU errors and numerical tests fail on them.

The WGSL implementation preserves tiles, DepthU and Stream-K work partitioning.
Packed 16-byte vectors stage FP16 operands, with the next DepthU chunk prefetched
before computing the current one. Generated fixed matrix operations use named
accumulators and reuse operand fragments. Explicit subgroup-row bounds help Tint
retain constant matrix-load strides while keeping robustness enabled.
Performance and profile calibration require separate measurement.
See [validation](../../docs/webgpu-validation.md), [portable tests](../../tests/webgpu/README.md) and
[the C++ browser adapter](../../tests/webgpu/adapters/gpu.cpp).
