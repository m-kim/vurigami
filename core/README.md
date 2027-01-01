# Vurigami core

`Vurigami::Core` contains the C++17 kernel catalogue, ranking profiles and Stream-K
partition/workspace calculations shared by GPU backends. It has no GPU SDK or
runtime dependency. Public matrix axes use column-major BLAS conventions.
The existing FP16 TN and NT cooperative catalogues and fitted scores are preserved.

Build and test without a GPU SDK from the repository root:

```sh
cmake -S . -B build/core -DVURIGAMI_BUILD_VULKAN=OFF
cmake --build build/core
ctest --test-dir build/core --output-on-failure
```

Installed consumers use `find_package(Vurigami 0.1 CONFIG REQUIRED COMPONENTS Core)` and link
`Vurigami::Core`. Include `<vurigami/core/layouts.hpp>` for the orientation-aware
catalogue, enumeration and scoring interfaces. These interfaces expose the
prototype's existing model structures; profiles remain specific to the currently
supported device family and have not been retuned during extraction.

## Matrix formats

Both backends compute `C = op(A) * op(B)` with FP32 accumulation and output.
Set `Gemm::input_type` to `InputType::BF16` for both operands. Omitting the
field keeps FP16. Rebuild C++ consumers after this struct change. The first
letter of the orientation applies to A and the second to B. Dimensions and
strides are measured in elements.

| Layout | A at (i,q) | B at (q,j) | Minimum lda, ldb | A, B storage in elements |
|---|---|---|---|---|
| NN | i + q lda | q + j ldb | M, K | K lda, N ldb |
| NT | i + q lda | j + q ldb | M, N | K lda, K ldb |
| TN | q + i lda | q + j ldb | K, K | M lda, N ldb |
| TT | q + i lda | j + q ldb | K, N | M lda, K ldb |

Each input element takes two bytes. C uses `i + j * ldc` and needs
`4 * N * ldc` bytes including final padding. The portable path needs M, N
and K divisible by 16, input strides divisible by 8, and ldc at least M.
Device limits and 32-bit indexing also apply. NN and TT read their physical
layouts directly. No transposition buffer is necessary. For BF16, each
16-bit payload becomes the upper half of a float in the shader. This
preserves the BF16 exponent range without a native matrix extension.

```cpp
#include <vurigami/core/layouts.hpp>
using namespace vurigami_layouts;
Problem p{192,32,576,200,592,199,Orientation::NN,InputType::BF16};
for (const auto& plan : enumerate(p)) {
    double cost = score(p,plan,false); // Lower relative cost is preferred.
    // Check plan.workspace, plan.groups and plan.kernel against device limits.
}
```

`kernels(orientation,input_type)` and `enumerate(problem)` use the nine portable
geometries for every BF16, NN and TT request. The cost model estimates work,
traffic and split reductions. It has no per-layout calibration. FP16 TN and
NT use the original matrix catalogue by default. For a device without matrix
support, the backends request `portable_plans` explicitly and derive thread
and shared memory counts using `portable_geometry`.

For execution with a Vulkan context use
`ctx.prepare(vurigami::Gemm{192,32,576,200,592,199,vurigami::Orientation::NN,vurigami::InputType::BF16})`.
WebGPU uses the same descriptor under `vurigami::webgpu`. Bind buffers using
the extents reported by the selected plan. A zero workspace limit requests
whole tiles.
