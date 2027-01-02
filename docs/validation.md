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
| Full SmolLM2-135M F16 smoke | 621 Vurigami dispatches across four shapes and three selected configurations |

The complete-model test used context 256, batch/microbatch 32, greedy sampling
and eight requested output tokens for one repeated-story prompt. Generated text
differed between Vurigami-enabled and disabled runs. The adapter rounds FP32
activations to FP16 before GEMM and uses FP32 accumulation/output. The test
establishes integration and execution, not full-model numerical equivalence or
quality. The reference was llama.cpp's own Vulkan KHR path with Vurigami disabled;
it was not a cuBLASLt/CUTLASS performance comparison.

The pinned llama.cpp integration requires `GGML_VK_DISABLE_COOPMAT2=1` for the
validated configuration. Its historical optional NV cooperative-matrix-2 path
produced Vulkan validation errors with the recorded driver/toolchain. Both final
model runs used the KHR path. The library requires callers to enable and declare
`computeFullSubgroups` and requests full subgroups for its matrix pipelines.

The original checks above used FP16 inputs and FP32 accumulation/output,
with alpha=1 and beta=0. The current [numerical contract](../core/README.md#matrix-formats)
also covers BF16, partial tiles and GEMV/decode. Both GPU backends run
`tests/formats.cpp` against a CPU reference across all four layouts, including
odd strides, single-row and single-column products and a large tile grid.
Quantized loaders, batching and fused epilogues remain outside library coverage.
TN selection retains the experimental coefficients. NT reuses those coefficients
as an unfitted extrapolation.

The source commit includes the runnable example and graph tests. Large local
experiment logs, frozen datasets, downloaded dependencies and checkpoints are
kept outside the source distribution. CPU public-API contract checks run in CI;
GPU tests require the supported device and are invoked explicitly.

## Portable conformance baseline

The test expansion on 2026-12-25 established a versioned behavioral contract for
language ports. [The test guide](../tests/README.md) contains commands;
[the protocol](../tests/PROTOCOL.md) specifies a language-neutral JSON
Lines adapter. Fixtures and independent mathematical checks run without a GPU.
Exported requests can be executed elsewhere and their responses replayed through
the same verifier. Selector snapshots explicitly pin the current SM75 profile;
they do not claim that its selected configuration is optimal.

| Check | Recorded local result |
|---|---|
| CPU conformance | 1,137/1,137 cases passed |
| Oracle and wire tests | Seven tests passed, plus the original empty-object contract test |
| Standalone source | Release build and tests passed outside the experiment directory |
| Installed consumer | Built, linked and ran against the standalone installation |
| Export/replay | All 1,137 saved request/response pairs passed verification |
| GCC production C++ coverage | 263/264 executable lines (99.62%), 646/844 branches (76.54%) in a fresh run |
| Semantic mutations | All eight introduced bugs were detected |
| Sanitizers | Address, undefined behavior and leak checks passed |
| Embedded GPU configurations | All 46, each in whole-tile and split-tile modes |
| Numerical GPU suite | 110 cases, two executions per case, 4,966,400 final output elements checked |
| GPU buffer checks | Guards, output padding and input immutability passed |
| Vulkan core and synchronization validation | Zero errors in shader suite and public API example |
| Historical experiment integrity | 473 frozen hash observations unchanged |

The physical GPU run used the same RTX 2060 Mobile / driver listed above. The
new suite ran the shipped embedded shaders and shared reducer; it did not rerun
full-model quality or performance comparisons. The default CPU suite uses a
Vulkan test double that observes the real library's calls. It does not execute
GLSL or establish portability to another GPU. The uncovered C++ line handles
allocation failure during cache-map insertion; gcov branch counts include
compiler-generated exception paths. Numerical tolerances permit FP16 subnormal
flushing. No claim of exhaustive floating-point or real device-loss coverage is
made.

The repository workflows now define Debug/Release conformance, installed-consumer,
sanitizer, coverage and mutation jobs. Physical GPU validation is a separate
manual workflow requiring a `vurigami-sm75` self-hosted runner. Local checks passed;
the new GitHub workflows have not been executed remotely in this session. Local
machine-readable evidence is under `results/testing/` and remains excluded from
the source distribution.

## Root CMake layout

The maintained build now starts at the repository root and requires CMake 3.23+.
Tests live in `tests/`; the library and example have their own target definitions.
Debug, Release, coverage, sanitizer and physical GPU configure/build/test presets
are checked in. The CMake package is `Vurigami` with target
`Vurigami::Vulkan`.

After migration, Debug/Release CPU conformance, saved-response replay, all eight
semantic mutations, sanitizer/leak checks and the 110-case GPU suite passed again.
GCC production line coverage remained 263/264 (99.62%); this build recorded
636/844 branches (75.36%), including compiler-generated exception paths. Installed
and relocated consumers passed. An embedded-consumer check verified that the
parent's language settings are preserved and that tests, examples, Python discovery
and installation stay disabled by default when embedded. CI uses the same presets
and includes the embedded-consumer check; remote workflows have not run here.

The earlier root CMake file described the experimental build. Its exact original
contents are archived locally at `results/cmake-migration/legacy-root-CMakeLists.txt`.
The historical integrity audit accounts for 472 observations at their original
paths and that one archived observation; frozen manifests were not rewritten.
The earlier validation tables describe their recorded pre-migration state.
Current logs and the migration report are under `results/cmake-migration/`.
