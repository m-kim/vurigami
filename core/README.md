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

M, N and K must be positive. Any leading dimensions at least as large as the
minimums above are valid, including odd strides. C uses `i + j * ldc`, with
`ldc >= M`, and needs `4 * N * ldc` bytes including final padding.
Device limits and 32-bit indexing also apply.

Each input element takes two bytes. The shaders read packed 32-bit words.
Round the total byte size of each input up to a multiple of four. For example,
an input of 627 elements needs 1,256 bytes. The final two bytes are ignored.
Use `Problem::a_bytes()` and `b_bytes()` or the selected plan's byte extents.
There is no rounding between columns. NN and TT read their physical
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

`kernels(orientation,input_type)` lists the aligned catalogue. `enumerate(problem)`
returns plans for the first compatible family. FP16 TN and NT try cooperative
tiles first. All formats can use the nine aligned portable geometries when
M, N and K are divisible by 16 and both input strides are divisible by eight.
The backends use `select_plan` to apply device and workspace limits before
choosing the lowest-cost plan within a family.

When no aligned plan fits, the selector ranks guarded 4×4 kernels, including
narrow tiles for M=1 or N=1. The model rounds up the tile grid and K steps,
charging for unused lanes and work in partial tiles. The shader zero-fills
out-of-range loads, writes only valid C elements and needs no workspace.
When the grid exceeds the dispatch limit, each workgroup walks additional
tiles at a stride of `plan.groups`. The portable cost model is a heuristic.

For execution with a Vulkan context use
`ctx.prepare(vurigami::Gemm{192,32,576,200,592,199,vurigami::Orientation::NN,vurigami::InputType::BF16})`.
WebGPU uses the same descriptor under `vurigami::webgpu`. Bind buffers using
the extents reported by the selected plan. A zero workspace limit requests
whole tiles.
