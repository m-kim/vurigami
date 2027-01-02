# Vurigami test adapter protocol, version 1

This protocol belongs to the conformance tests, not the installed library ABI.
Adapters can be implemented in any language. The reference adapters are
[cpp.cpp](adapters/cpp.cpp) (mock Vulkan) and [gpu.cpp](adapters/gpu.cpp) (real GPU).
The [wire schema](protocol-v1.schema.json) describes the common envelope. Detailed
operation examples and expected fields are in [fixtures/](fixtures/).

## Transport and common envelope

Read UTF-8 JSON Lines from stdin until EOF. Produce exactly one response per input
line, in order, flushing each response. Send diagnostics to stderr only. Each
request contains `protocol: 1`, an `id` and an `op`. Echo the protocol and ID in
the response. IDs are strings or unsigned 64-bit integers. Object key order has
no meaning. Integers must remain exact, including `18446744073709551615`.

```json
{"protocol":1,"id":"TN/basic","op":"plan","problem":{"orientation":"TN","m":96,"n":32,"k":640}}
```

Successful responses contain `status: "ok"` and `result`. Expected API failures
use `unsupported_device`, `unsupported_operation`, `invalid_argument`, or
`vulkan_error`. Every valid CPU operation returns an `audit` after all request
objects have been destroyed, including expected API failures. Error messages are
diagnostics; their wording is not compared.

Malformed JSON, duplicate keys, invalid protocol versions, invalid numeric wire
types/ranges and missing mandatory envelope fields return `adapter_error`. If an
ID was decoded before the error, echo it; otherwise return `id: null`. Recover
and process subsequent lines. Empty/default public objects are API errors, not
transport errors. A dimension of zero is valid on the wire and rejected by the
API; a dimension larger than uint32 is a wire error.

## Public operation descriptions

`problem` contains unsigned 32-bit `m`, `n`, `k`, `lda`, `ldb`, `ldc`, and
`orientation` (`TN` default, or `NT`). Missing strides default to packed storage.
All are **column-major BLAS public axes**, not internal shader row-major axes:

| Layout | A index | B index | C index | Packed lda, ldb, ldc |
|---|---|---|---|---|
| TN | q + row*lda | q + col*ldb | row + col*ldc | k, k, m |
| NT | row + q*lda | col + q*ldb | row + col*ldc | m, n, m |

Inputs are FP16 with FP32 accumulation/output, alpha=1 and beta=0. Padded
strides are expressed in elements. Plan byte extents cover the complete
physical rectangle, including trailing padding in the final column.
TN uses M*lda and N*ldb input elements. NT uses K*lda and K*ldb.
Round each input up to a complete 32-bit word, or `4 * ceil(elements / 2)`
bytes. JSON input arrays contain only the physical elements. C uses
`4 * N * ldc` bytes.

| op | Inputs beyond the envelope | Result |
|---|---|---|
| capabilities | optional `environment`, `handles` | supported, family, vendor_id, device_id, subgroup_size |
| catalog | none | 46 public-axis kernel descriptions |
| empty | `method`: query, attach, info, bind, record | expected invalid_argument |
| plan | `problem`, optional `workspace_limit`, `warm_cache`, `repeat` | public PlanInfo |
| bind | same, optional `bindings` array | plan, invocations |
| record | same, optional `record_repeats`, `release_owners`, `null_command` | plan, invocations, optional retained_live |
| moved_context | `problem` | expected invalid_argument on moved-from context |
| parallel_prepare | `problem`, options | eight selected kernel IDs after 8x8 preparations |
| enumerate | `problem`, optional `warm_cache` | legal plans with scores |
| make_plan | `problem`, `kernel_id`, `groups`, optional `kernel`, `profile` | legal and, if legal, plan |
| rank | `problem`, optional warm_cache, invalid_cost, invalid_storage | ranked plan IDs/scores, or API error |

`workspace_limit` defaults to 32 MiB; `warm_cache` defaults false. `repeat` and
`record_repeats` default to one. `release_owners` destroys the Context and Plan
before recording retained Invocations. `parallel_prepare` joins all workers
before producing the response.

PlanInfo fields are `kernel`, `family`, public tile `m`, `n`, `depth_u`, `groups`,
`split_tiles`, `workspace_bytes`, `a_bytes`, `b_bytes`, `c_bytes`, `extrapolated`.
Internal plan descriptions additionally expose `id`, nested `kernel`, `tiles`,
`iterations`, `slots`, `partial_segments`. Kernel descriptions expose `id`,
`m`, `n`, `depth_u`, `wave_m`, `wave_n`, `threads`, `shared_bytes`.

`bindings` is an array of objects with optional `a`, `b`, `c`, `workspace` views.
Each view overrides `buffer` (uint64 token), `offset` (uint64 bytes), `bytes`
(uint64 accessible length). Defaults are tokens 11,12,13,14, offset 256 and the
plan's required lengths. Token 0 is a null handle. Token equality represents
the same VkBuffer. Aliasing through separately bound physical memory remains a
caller responsibility. With no bindings array, bind one default invocation.

Optional `handles` booleans `instance`, `physical`, `device` default true; false
supplies a null handle. `pipeline_cache` defaults to token 0. Optional `enabled`
booleans declare the logical-device features actually enabled; all default true:
`cooperative_matrix`, `shader_float16`, `storage_buffer_16bit`,
`vulkan_memory_model`, `vulkan_memory_model_device_scope`, `compute_full_subgroups`.

## Synthetic device and audit

`environment.caps` overrides the known supported SM75 test device. Fields include
vendor_id, device_id, api_version, subgroup_size, subgroup_stages, subgroup_operations,
cooperative_matrix_extension, subgroup_control_extension, matrix_query and
feature booleans named above. `matrix_shapes: false` reports no matrix modes;
`matrix_m`, `matrix_n`, `matrix_k`, `matrix_a`, `matrix_b`, `matrix_c`,
`matrix_result`, `matrix_scope` and `saturating` override the single reported mode
(see fixtures for Vulkan integer enum values). `environment.limits` overrides
`max_storage_buffer_range`, `storage_alignment`, `max_shared`, `max_invocations`,
`max_workgroup_x`, `max_dispatch_x`.

`environment.fail` contains `function` and one-based `nth`; that mocked Vulkan
call fails on that occurrence. The function tokens and all injected locations
are enumerated in `api-v1.json`. `environment.partial_pipeline: true` additionally returns a
pipeline handle on failed pipeline creation, to verify cleanup.

The audit normalizes Vulkan behavior rather than native object representations:

* `live`: number of retained tracked handles after the operation (must be zero).
* `created` / `destroyed`: counts by resource kind. Descriptor sets are destroyed
  when their pool is destroyed. `calls` counts normalized Vulkan function tokens.
* `events`: ordered observations. Pipeline events contain shader TN/NT/reduce,
  full_subgroups, specialization values and cache token. Descriptor events contain
  numbered bindings with buffer tokens/byte ranges. Push events contain the
  uint32 words; dispatch events contain the 3-D grid. Barrier events contain
  stage/access masks. Bind events identify command order.

The runner validates these events against independent public-layout expectations.
A port may use its own test double or observer to supply this trace; it need not
copy the C++ mock. Resource creation calls are not a general permanent API promise;
changing lifecycle architecture requires deliberate fixture/protocol review.

`make_plan` permits kernel overrides `m`, `n`, `depth_u`, `wave_m`, `wave_n`, and
profile overrides `compute_units`, `shared_workgroup` for invalid-plan coverage.
`rank` accepts invalid_cost `negative`/`nan` and invalid_storage true. These are
test seams for the selector, not new public library functions.

## Physical GPU operation

`op: "gemm"` uses the same envelope and public `problem`, plus `kernel`, `plan`,
`a_f16_bits`, `b_f16_bits`, `repeats`. The kernel fields are described above.
The plan supplies `groups`, `slots`, `split_tiles`, `workspace_bytes`. Input
arrays hold physical storage as unsigned 16-bit IEEE 754 bit patterns, including
padding. Execute the requested kernel configuration directly, independent of the
selector, so every shipped shader configuration is testable.

Return `status: "ok"` with `result.c_f32_bits`: unsigned 32-bit IEEE 754 values in
logical column-major order (M*N elements, no padding). Also return booleans
`guards_ok`, `padding_ok`, `inputs_unchanged`. Preserve/verify allocation guards,
poison output before each repetition, and reuse scratch between repetitions.
Return the final repetition's result. This operation does not return a mock audit.
NaNs/infinities travel as bits; JSON floating NaN/Infinity tokens are forbidden.
Validation messages go to stderr and are checked by the GPU runner.

## Compatibility and fixture review

`run.py --export-requests` emits the authoritative request stream for the current
fixtures and seeded properties. `--responses` validates a saved response stream
against the same expectations. Explicit failures, ID/version mismatches, missing
responses and extra responses fail the run. Fixture subsets use `--only TEXT`.

Keep version 1 behavior stable during a language port. Review intentional policy
changes separately from translation. Preserve invariant tests when updating
profile-specific selector snapshots; a snapshot match is not evidence of speed.
