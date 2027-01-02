# C++ WebGPU API

Include `<vurigami/webgpu.hpp>` and link `Vurigami::WebGPU`. The same C++ source is
compiled natively against Dawn and to WebAssembly through Emdawnwebgpu. No Vulkan
header, Vulkan command buffer or Vulkan SPIR-V is part of this port.

## Kernel selection

Call `query(adapter)` before creating the device. When `subgroup_matrix` is true,
the adapter supports FP16 → FP32 matrices with 32-lane subgroups.
`matrix_size` identifies the square fragment size (16 or 8), or zero for
portable WGSL. Selection prefers confirmed shapes, then larger fragments.
The 8×8×8 path uses four output fragments and two K steps for each logical
16×16×16 multiply. It preserves the tile catalogue, packing, Stream-K
partitioning and reduction. The SM75 cost model is extrapolated for this path.
The native example runner selects Metal on macOS.
Enable `ShaderF16`, `Subgroups` and `ChromiumExperimentalSubgroupMatrix` together
to use that path. When `requires_subgroup_size_control` is true, also enable
`SubgroupSizeControl`. The matrix shader then requests `@subgroup_size(32)`.
The adapter and the selected matrix configuration must both support that size.
When Chrome omits the matrix-specific subgroup bounds on a variable-width
adapter, `query` sets `matrix_probe_required` and defaults to portable WGSL.
The browser runner requests the matrix and size control features, then sets
`AttachInfo.probe_matrix` to prepare TN and NT shaders inside a validation
error scope. The runner also validates 8×8×8 shaders on fixed-width adapters.
It keeps the context on success and creates a portable context
on rejection. No work is dispatched during this check. See `examples/app.hpp`.
The benchmark reports the selection reason in its runtime capabilities.
Larger matrix tiles need increased device limits. Unknown
adapter IDs require `AttachInfo.allow_extrapolated_profile=true` for this SM75
profile. NT matrix plans always carry the extrapolated flag.

A default device selects `portable-wgsl` whenever the adapter or enabled device
lacks those features. For example, Chrome on macOS can run with an empty
required feature list. The library borrows the adapter and device for the
lifetime of their plans, invocations and queued work.

The aligned portable selector considers 16, 32 and 64 along each output axis,
with K steps of 16. It runs when M, N and K are multiples of 16 and both input
strides are multiples of eight elements. Each invocation computes a 4×4 block. The shader
unpacks pairs of FP16 or BF16 values into FP32 workgroup memory and reuses the core
Stream-K partition, workspace and reduction logic. The relative cost estimates
input traffic, workgroup utilization and reduction traffic. The 32-group
parallelism estimate is a heuristic, independent of subgroup size. Portable
plans are marked extrapolated until device-specific calibration is available.

When no aligned plan fits, a guarded portable shader handles partial tiles.
It zero-fills out-of-range inputs and writes only valid output elements.
These plans use one dispatch and no workspace. `portable_direct` also works
for guarded tiles and avoids workgroup memory and barriers.

`prepare()` validates geometry, indexing, leading dimensions, enabled device
limits and workspace budgets, ranks legal candidates, and caches their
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

* `C = op(A) * op(B)` with FP16 or BF16 inputs and FP32 accumulation/output.
* NN, NT, TN and TT use [column-major element strides](../../core/README.md#matrix-formats).
  Use `Gemm{M, N, K}` for packed FP16 TN, or
  `Gemm::packed(M, N, K, orientation, input_type)` for other packed inputs.
* Every BF16, NN and TT request uses portable WGSL even if the adapter
  exposes subgroup matrices. Whole, split and direct variants share the format.
* Any positive M, N and K, including GEMV and odd leading dimensions, within
  32-bit shader indexing and device limits. Use the plan's `a_bytes` and
  `b_bytes` to include the final packed word for odd input element counts.
* Quantization, batching, arbitrary alpha/beta and fused epilogues remain
  outside this prototype.

Statuses separate invalid arguments, unsupported devices/operations and immediate
WebGPU creation/status failures. WebGPU validation and device loss can arrive
asynchronously; the application must handle its WebGPU callbacks/error scopes.
`prepare()` is synchronous host API construction, not a device-completion fence.
The example captures uncaught WebGPU errors and numerical tests fail on them.

The subgroup matrix implementation preserves the original tiles and DepthU.
Packed 16-byte vectors stage FP16 operands, with the next DepthU chunk prefetched
before computing the current one. Generated fixed matrix operations use named
accumulators and reuse operand fragments. Explicit subgroup-row bounds help Tint
retain constant matrix-load strides while keeping robustness enabled.
Performance and profile calibration require separate measurement.
See [validation](../../docs/webgpu-validation.md), [portable tests](../../tests/webgpu/README.md) and
[the C++ browser adapter](../../tests/webgpu/adapters/gpu.cpp).
