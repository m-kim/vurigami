# Shared-core and backend integration

Validated locally on 2026-12-25. Vurigami now contains the shared core and both
GPU backends. The first local commit, `12300cc`, extracted the core; the following
integration moves Vulkan to `backends/vulkan` and imports WebGPU under
`backends/webgpu`.

## Compatibility and repository layout

The kernel catalogue, ranking coefficients and Stream-K calculations are retained.
Core extraction changes include paths only; [core provenance](../core/provenance.json)
records both origin and current hashes. The shared mathematical oracle, generated
cases, GPU runner, selector snapshots and numerical fixtures retain their original
contents. Backend-specific API fixtures, resource audits and command checks remain
separate.

Vulkan preserves `<origami/vulkan.hpp>`, the `origami` namespace and
`Origami::Vulkan`. WebGPU uses `<origami/webgpu.hpp>`, the `origami::webgpu`
namespace and `Origami::WebGPU`. Both link `Origami::Core`. WebGPU consumers from
the former standalone prototype must update their C++ namespace references and
build from this repository's root.

The previous sibling `~/Projects/webgpu_origami` directory was moved into this
repository. Its original source, build trees and results are preserved locally in
ignored `results/migration/webgpu_origami`; its SDKs now live in
`.deps/webgpu`. Old build trees retain their old absolute paths and are historical
evidence. All integration validation uses newly configured build trees. The
source hash inventory is `results/migration/webgpu-source-before.json`.
Historical experiment directories and unrelated untracked files are unchanged.

## Local validation

| Check | Result |
|---|---|
| Core without either GPU SDK | 907 cases passed |
| Combined native Vulkan contract | 1,137 cases passed, plus seven protocol/oracle units |
| Combined native WebGPU contract | 1,114 cases passed, plus eight protocol/oracle units |
| C++ WebAssembly under Node | 1,114 cases and eight units passed |
| C++ WebAssembly in Chromium | 1,114 cases passed |
| Browser example with tests disabled | Four selector demo operations passed |
| Default browser capability gate | Explicit unsupported-device result passed without the FP16 override |
| Both APIs in one native process | Build-tree and relocated installed consumers passed |
| Individual installed packages | Core, Vulkan, native WebGPU and Wasm WebGPU consumers built and ran |
| Embedded project isolation | Vulkan and WebGPU consumers passed with parent tests enabled; no library tests, examples or Python discovery |
| Standalone Vulkan distribution | Source build, relocated installed consumer and archive checks passed |
| Vulkan physical GPU | 110 numerical cases, all 46 configurations, plus caller-owned public API example passed |
| Native WebGPU physical GPU | 110 numerical cases, all 46 configurations passed |
| Chromium WebGPU physical GPU | 110 numerical cases, all 46 configurations and four selector demo operations passed |
| Combined ASan/UBSan/leak checks | Passed |
| Combined production `.cpp` coverage | 393/394 lines (99.75%); 978/1,274 branches (76.77%) |
| Mutation checks | Eight Vulkan and ten WebGPU mutations detected, including the shared Stream-K boundary mutation in both suites |

Counts overlap across suites. Each numerical GPU suite checks 4,966,400 final
output elements after two executions per case. Coverage includes two core model
translation units and the two backend implementations; headers, shaders and GPU
runtime internals are outside that metric. Branch counts include generated
exception paths. LeakSanitizer required process-inspection access outside the
execution sandbox.

The moved selector snapshots are now mandatory: a missing fixture fails the
runner instead of silently reducing the test count. Both backends consume the
same fixture path. Native and Wasm use separate archives compiled from the same
core source. No ranking/profile retuning or performance-equivalence claim is part
of this refactor.

Raw local reports and logs are under `results/migration/validation`. Physical GPU
checks used the RTX 2060 Mobile and the existing process-local Dawn FP16 override
for driver 580.196.07. CI workflows cover core-only, Vulkan, native WebGPU, Wasm,
instrumentation and combined installed consumers. Physical GPU/browser workflows
remain opt-in; remote CI has not been run as part of this local change.
