# Vurigami Vulkan backend

An installable C++17 library that selects precompiled GEMM shaders and schedules
Stream-K work. Use `select_kernel()` to build pipelines in your own runtime, or
`Context::prepare()` to let Vurigami manage pipelines and record commands.

Vulkan selects the largest supported square subgroup matrix, preferring
16×16×16 over 8×8×8. Both require FP16 inputs and FP32 accumulation and output.
The selected dimension is available in `Capabilities::matrix_size` and
`PlanInfo::matrix_size`. Both paths use the same 23 configurations and 12
macrotiles per orientation. Only the 16×16×16 TN profile on NVIDIA
`10de:1f15` (SM75, RTX 2060 Mobile) is calibrated. Other devices, 8×8×8 and
NT use extrapolated rankings, flagged by `PlanInfo::extrapolated_profile`.

The portable Vulkan 1.2 compute path uses packed FP16 or BF16 inputs, FP32 vectors
and a 4×4 output block per invocation. It shares WebGPU's nine aligned tile
geometries, 16-wide K steps and Stream-K scheduling. It needs no optional
matrix, subgroup or FP16 features. It runs when hardware support or enabled
features are missing, when no cooperative tile fits, and for all BF16, NN and TT requests.
If no aligned tile fits, `select_kernel()` returns a precompiled guarded SPIR-V
kernel. It handles partial M, N and K tiles in a single dispatch with no
workspace. For example, `select_kernel(caps, {1, 4097, 513})` uses this path.
The query reports the preferred device path. Check `plan.info().matrix_size`
for the actual selection (4, 8 or 16). A 4 indicates the software tile size.

## Build and install

Run from the repository root (CMake 3.23+):

```sh
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/library-install"
cmake --build build/release -j 4
ctest --test-dir build/release --output-on-failure
cmake --install build/release
```

A Vulkan development package and C++17 compiler are required. SPIR-V is embedded
in the library: normal builds and consumer builds require neither a shader
compiler nor CUDA. The Vulkan driver compiles pipelines during preparation.
If the Vulkan SDK is installed in a custom location, configure CMake's Vulkan
include/library paths or its SDK environment as appropriate for that installation.
Tests additionally require Python 3.9+ (standard library only); disable them with
`-DBUILD_TESTING=OFF` when building only the installed library.

Consumers use the installed package:

```cmake
find_package(Vurigami 0.1 CONFIG REQUIRED COMPONENTS Vulkan)
target_link_libraries(my_application PRIVATE Vurigami::Vulkan)
```

Set `CMAKE_PREFIX_PATH` to the installation prefix. A consumer that already
supplies a Vulkan loader must ensure it uses the same loader as this package.
The current API is C++ and has no stable binary ABI promise; rebuild applications
against the installed headers and library. Maintainers can regenerate embedded
shaders with [tools/rebuild_shaders.py](tools/rebuild_shaders.py).

## Retrieve a precompiled kernel

Query the physical device once. The resulting snapshot includes the device limits
needed to select kernels for any number of shapes. Selection runs on the CPU
without a logical device, Vulkan calls, GPU memory, shader compilation or tuning.

```cpp
#include <vurigami/vulkan.hpp>

const auto caps = vurigami::query(instance, physical);
const auto plan = vurigami::select_kernel(caps, {192, 32, 576});  // packed TN

VkShaderModuleCreateInfo module{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
module.pCode = plan.gemm.spirv;
module.codeSize = plan.gemm.spirv_bytes;
const auto specialization = plan.gemm.specialization_info();
const auto workspace_bytes = plan.info.workspace_bytes;
```

Use `Gemm::packed(M, N, K, orientation, input_type)` for any of the four layouts.
The input type defaults to FP16. Specify all three leading dimensions in
`Gemm` for padded matrices. Pass `PrepareOptions{0}` as
the third argument to select a single dispatch with no workspace. An unsupported
shape raises `Error` with `Status::unsupported_operation`.

Before device creation, use `plan.required_features` and the extension requirements
below. For an existing logical device, first restrict the snapshot to the features
you enabled, then reuse it for each selection.

```cpp
const auto target = caps.with_enabled(enabled);
const auto nt = vurigami::Gemm::packed(M, N, K, vurigami::Orientation::NT);
const auto direct = vurigami::select_kernel(target, nt, {0});
```

The returned `KernelPlan` contains the complete dispatch information.

1. Create a pipeline layout with `descriptor_layout` at set 0 and `push_range`.
   Populate the four storage buffers with `plan.descriptors(bindings)`. This
   validates the views, maps public A and B to shader order and handles the
   unused scratch binding on direct stores.
2. For each dispatch, use its SPIR-V, `entry_point`, `stage_flags` and
   `specialization_info()` for the compute stage. Omit specialization when
   `mapEntryCount` is zero. When `required_subgroup_size` is nonzero, chain
   `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` to the stage.
   The driver creates a device-specific pipeline from SPIR-V. Cache it by
   module, specialization values and subgroup settings within that device and layout.
3. Bind the descriptors and GEMM pipeline, push `plan.push_constants` unchanged
   and dispatch `plan.gemm.grid` using its x, y and z workgroup counts.
4. If `plan.reduction` is present, insert `plan.reduction_barrier` with compute
   shader stages on both sides. Bind the reduction pipeline and dispatch its
   grid with the same descriptors and push constants.

SPIR-V pointers reference immutable library storage. The specialization view
borrows values from the dispatch, so obtain it after copying or moving the plan
and retain the dispatch through pipeline creation. The [Vulkan execution
backend](src/vulkan.cpp) implements these steps using the same selector.

## Let Vurigami record commands

1. Call `vurigami::query(instance, physical_device)` before logical-device
   creation. An unsupported result includes a reason and can route to another
   implementation.
2. For portable compute, leave `AttachInfo::enabled` empty. To use a supported
   16×16×16 or 8×8×8 matrix, enable `VK_KHR_cooperative_matrix` and these features:
   `cooperativeMatrix`, `shaderFloat16`, `storageBuffer16BitAccess`,
   `vulkanMemoryModel`, `vulkanMemoryModelDeviceScope`, and `computeFullSubgroups`.
   On Vulkan 1.2 also enable `VK_EXT_subgroup_size_control`; Vulkan 1.3 promotes
   that extension. Kernels use 32 lanes. If the query reports
   `requires_subgroup_size_control`, enable `subgroupSizeControl` and declare
   `EnabledFeatures::subgroup_size_control` so the pipeline can request 32 lanes.
3. Attach the existing instance, physical device and logical device. Declare
   the features actually enabled; physical support alone does not enable them.
4. Prepare a GEMM plan, allocate the reported workspace from the application's
   memory allocator, and bind views of its buffers.
5. Record the immutable invocation into a recording primary or secondary
   compute-capable command buffer, outside a render pass. Submit normally.

```cpp
#include <vurigami/vulkan.hpp>

// Populate this from the features enabled when creating the device.
// An empty declaration selects the portable 4x4 path.
vurigami::EnabledFeatures enabled{};
vurigami::Context context({instance, physical, device, enabled, pipeline_cache});
// Public column-major TN: A stored K x M, B stored K x N, C stored M x N.
vurigami::Gemm description{M, N, K, lda, ldb, ldc, vurigami::Orientation::TN};
auto plan = context.prepare(description, vurigami::PrepareOptions{32 * 1024 * 1024, false});
auto invocation = plan.bind({a_view, b_view, c_view, workspace_view});
// Record application's input dependencies first.
invocation.record(command_buffer);
// Record application's dependencies for output consumers afterwards.
```

See [examples/caller_owned.cpp](examples/caller_owned.cpp) for a complete device
creation, allocation, command submission and CPU-checked execution example.

`prepare()` performs selection and caches pipelines by kernel configuration.
Reuse plans for repeated shapes. `bind()` allocates a descriptor set/pool, giving
each invocation independent immutable bindings. Reuse invocations for stable
buffer addresses; `record()` allocates nothing and performs no descriptor update.
The application can prepare several invocations before recording any of them.

`record()` inserts the compute-write to compute-read barrier required between
Stream-K partials and reduction. External input/output dependencies and workspace
reuse dependencies belong to the caller. It changes compute pipeline, descriptor
set and push-constant state; bind application state again before another shader.
Retain invocations, all borrowed buffers and the logical device until execution
completes. Retain an invocation for as long as its command buffer may be replayed.
Do not concurrently reuse writable output or workspace ranges. Different
invocations can share workspace when ordered by an appropriate compute barrier.

Each buffer must have `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT` and bound memory.
View offsets must satisfy `minStorageBufferOffsetAlignment`; byte lengths must
describe actual accessible ranges. The library checks required extents, offset
alignment, descriptor limits and overlapping writable ranges on the same
`VkBuffer`. The caller prevents aliasing through distinct Vulkan buffers bound
to overlapping memory. Inputs may share read-only ranges. A zero-workspace plan
ignores the workspace view and uses an unused internal descriptor alias of C.

Context preparation is internally serialized for pipeline-cache access. An
externally supplied `VkPipelineCache` still requires caller synchronization
against other users. Immutable plans/invocations may be read concurrently;
command buffers require the application's normal external synchronization.

## Initial operation coverage

* `C = op(A) * op(B)` with FP16 or BF16 inputs and FP32 accumulation/output.
* NN, NT, TN and TT use [column-major element strides](../../core/README.md#matrix-formats).
  The default is FP16 TN. Set `Gemm::input_type` to `InputType::BF16` for BF16.
* Any positive M, N and K, including GEMV and odd leading dimensions.
  Allocate the reported `a_bytes` and `b_bytes` to include the final packed
  word when an input has an odd element count. No per-column padding is needed.
* A zero workspace budget selects whole tiles. Aligned problems can also
  use Stream-K reductions when workspace is available.
* Quantized operands, batching, arbitrary alpha/beta and epilogues are
  outside this operation.
* Tensor indexing is bounded to 32-bit shader limits; descriptors are additionally
  bounded by the attached device's `maxStorageBufferRange`. Large tensors may
  require application-level decomposition beyond this prototype.

`vurigami::Error` supplies a `Status`. Applications can handle
`unsupported_device`/`unsupported_operation` as fallback decisions. Invalid
buffer descriptions and Vulkan failures have distinct status values.

## llama.cpp adapter and validation

[adapters/llama.cpp/README.md](adapters/llama.cpp/README.md) explains the isolated
integration with a pinned llama.cpp checkout. It uses the actual
Vulkan graph backend and caller-owned tensor buffers. FP32 activations use its
existing GPU conversion shader before the FP16 GEMM; weights stay in place.
Eligible shape tails and decode products use guarded GEMM. Quantized operations
and tensors outside the adapter's limits retain the existing paths.
The first integration keeps llama.cpp's existing fallback shader catalog.

Run `build/release/backends/vulkan/examples/vurigami_vulkan_example` explicitly on the supported GPU. It
checks TN/NT, padded layouts, nonzero offsets, NaN-poisoned output, CPU references,
guards, immutable bindings, workspace budgets and Stream-K reduction.
The [language-neutral conformance suite](../../tests/README.md) runs 1,137 CPU behavioral
cases without a GPU. Its [JSON Lines protocol](../../tests/PROTOCOL.md), reviewed fixtures
and independent mathematical oracles can validate a future language port. Optional
GPU tests execute all 46 shader configurations; sanitizer, coverage and mutation
commands are in the test guide. The installed-consumer link test also needs no GPU.
See [the validation summary](../../docs/validation.md) for the recorded scope and
limitations. Detailed local experiment data is outside the source distribution.

Shader attribution is retained in [LICENSE.NVIDIA](LICENSE.NVIDIA) and the shader
sources; library additions use [LICENSE](LICENSE). [provenance.json](provenance.json)
records the extraction sources. Historical frozen experiment files are preserved.
