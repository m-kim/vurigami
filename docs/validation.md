# Prototype validation

The initial GPU checks ran on NVIDIA SM75 device `10de:1f15` (RTX 2060 Mobile),
with driver 580.196.07, on 2026-12-25. These observations describe the initial
prototype; they are not cross-device or performance guarantees.

| Check | Observation |
|---|---|
| Caller-owned Vulkan execution | 12 TN/NT operations, 24 independent bindings |
| Numerical checks | CPU references, NaN output poison, padded strides, nonzero offsets and guards passed |
| Stream-K reduction | Exercised in both orientations |
| Actual llama.cpp graphs | Six matmul-to-scale cases, three repetitions each |
| Graph coverage | Direct/split GEMMs, FP16/FP32 activation inputs, unsupported-shape fallback and decode |
| Vulkan core and synchronization validation | Zero errors in the final library and graph runs |
| Standalone distribution | Build outside the experiment workspace and relocated installed-consumer test passed |
| Full SmolLM2-135M F16 smoke | 621 Origami dispatches across four shapes and three selected configurations |

The complete-model test used context 256, batch/microbatch 32, greedy sampling
and eight requested output tokens for one repeated-story prompt. Generated text
differed between Origami-enabled and disabled runs. The adapter rounds FP32
activations to FP16 before GEMM and uses FP32 accumulation/output. The test
establishes integration and execution, not full-model numerical equivalence or
quality. The reference was llama.cpp's own Vulkan KHR path with Origami disabled;
it was not a cuBLASLt/CUTLASS performance comparison.

The pinned llama.cpp integration requires `GGML_VK_DISABLE_COOPMAT2=1` for the
validated configuration. Its historical optional NV cooperative-matrix-2 path
produced Vulkan validation errors with the recorded driver/toolchain. Both final
model runs used the KHR path. The library requires callers to enable and declare
`computeFullSubgroups` and requests full subgroups for its matrix pipelines.

The numerical contract is currently FP16 inputs, FP32 accumulation/output,
alpha=1 and beta=0. Tail tiles, GEMV/decode, BF16, quantized loaders, batching and
fused epilogues remain outside library coverage. Unsupported cases can use an
application's existing implementation. TN selection retains the experimental
coefficients; NT reuses those coefficients as an unfitted extrapolation.

The source commit includes the runnable example and graph tests. Large local
experiment logs, frozen datasets, downloaded dependencies and checkpoints are
kept outside the source distribution. CPU public-API contract checks run in CI;
GPU tests require the supported device and are invoked explicitly.
