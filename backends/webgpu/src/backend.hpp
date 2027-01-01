#pragma once
#include <vurigami/webgpu.hpp>
#include <vurigami/core/layouts.hpp>
namespace vurigami::webgpu::detail {
// Internal conformance seam: exercise each legal shader independently of ranking.
struct Access { static vurigami::webgpu::Plan prepare_exact(const vurigami::webgpu::Context&,const Gemm&,const vurigami_layouts::Plan&,bool direct=false); };
}
