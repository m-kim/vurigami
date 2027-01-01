#pragma once
#include <origami/webgpu.hpp>
#include <origami/core/layouts.hpp>
namespace origami::webgpu::detail {
// Internal conformance seam: exercise each legal shader independently of ranking.
struct Access { static origami::webgpu::Plan prepare_exact(const origami::webgpu::Context&,const Gemm&,const origami_layouts::Plan&,bool direct=false); };
}
