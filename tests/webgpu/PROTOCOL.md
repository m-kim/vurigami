# JSON Lines conformance contract

The shared [version 1 schema](../protocol-v1.schema.json) includes both backend
error statuses and the WebGPU demo operation. Version 1 retains the original request/result envelope: UTF-8 stdin/stdout, one
response per request, exact uint64 JSON integers, protocol/id echo and structured
statuses. Diagnostics go to stderr. The CPU adapter exports `vurigami_request` in
Wasm; the GPU adapter exports `vurigami_gpu_request`. Their browser/Node bridges
pass JSON text, never implement the GEMM or selector in JavaScript.

See [the Vulkan protocol reference](../PROTOCOL.md) for the original numerical/storage/selector
request definitions; backend-specific Vulkan feature, descriptor, cache-handle,
barrier and push-constant requirements there are historical, not this API.

The WebGPU CPU adapter supports catalog, enumerate, make_plan, rank, plan, bind,
record, capabilities, empty, moved_context and parallel_prepare. Public axes,
leading dimensions, kernel IDs and numerical `gemm` requests are unchanged.
Immediate backend failures return `webgpu_error`; invalid wire data returns
`adapter_error`. The default Wasm adapter returns `unsupported_operation` for
parallel_prepare; native runs real threads.

`environment.caps` provides synthetic shader_f16, subgroups, subgroup_matrix,
subgroup_size, vendor_id, device_id, matrix_shapes, matrix_m/n/k, matrix_input and
matrix_result. `environment.enabled` names the three device feature booleans.
Limits retain neutral fixture names max_shared, max_invocations, max_workgroup_x,
max_dispatch_x, max_storage_buffer_range, storage_alignment, plus storage_bindings,
uniform_bindings, bindings and uniform_bytes. `buffer_sizes` / `buffer_usages`
map external buffer tokens to actual capabilities. `fail.function` / `fail.nth`
inject the WebGPU call tokens listed in the reviewed fixture.

`handles.adapter` and `handles.device` can request null handles. Request field
`allow_extrapolated_profile` is explicit opt-in for unknown vendor/device IDs.

Every valid CPU operation returns `audit` after object destruction: live, created,
destroyed, calls and events. Events observe pipeline kernel labels, bind-group
layout size, begin_pass, bind_pipeline, bind_group (bindings and 16 uint32 uniform
words), dispatch and end_pass. The independent runner verifies two ordered compute
passes when split reduction is required, no per-record buffer/bind-group creation,
operand reversal, immutable parameter ownership and a separate unused scratch
binding. It does not synthesize Vulkan calls.

GPU request/response buffers and tolerances are the original bit-pattern contract.
`use_selector: true` exercises ordinary preparation; otherwise the internal test
seam forces the requested legal kernel/grid. The `capabilities` operation reports
the actual device; `demo` builds and CPU-checks four public-API GEMMs in C++.
