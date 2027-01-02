// SPDX-License-Identifier: MIT
// Match Seismic's two-address ABI using typed pointers and opaque 64-bit
// slots. The shaders never perform integer arithmetic on device addresses.
#extension GL_EXT_buffer_reference : require
#ifdef VURIGAMI_VECTOR_INPUTS
layout(buffer_reference, std430, buffer_reference_align=16) readonly buffer InputData { uvec4 values[]; };
#else
layout(buffer_reference, std430, buffer_reference_align=4) readonly buffer InputData { uint values[]; };
#endif
layout(buffer_reference, std430, buffer_reference_align=4) writeonly buffer OutputData { float values[]; };
#ifdef VURIGAMI_REDUCTION
layout(buffer_reference, std430, buffer_reference_align=4) readonly buffer Partials { float values[]; };
#else
layout(buffer_reference, std430, buffer_reference_align=4) writeonly buffer Partials { float values[]; };
#endif
layout(buffer_reference, std430, buffer_reference_align=16) readonly buffer GemmArguments {
    InputData inputA;
    InputData inputB;
    OutputData outputC;
    Partials workspace;
    uvec2 scalar_results;
    uint M,N,K,lda,ldb,ldc,tm,tn,tk,mode,parts,groups,slots,reserved;
};
layout(push_constant, std430) uniform Push {
    GemmArguments arguments;
    uvec2 tables;
} pc;

// Public addresses stay in BLAS order. The kernels compute C transposed.
#define p pc.arguments
#define a p.inputB.values
#define b p.inputA.values
#define c p.outputC.values
#define scratch p.workspace.values
