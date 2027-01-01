#pragma once
#include "json.hpp"
#include <vurigami/core/gemm.hpp>
#include <stdexcept>

namespace test {
template<class Gemm>
Gemm gemm_problem(const Json& p, bool padded=false) {
    using namespace vurigami_layouts;
    const auto layout=p.text("orientation","TN"), type=p.text("input_type","FP16");
    Gemm g{p.at("m").u32(),p.at("n").u32(),p.at("k").u32()};
    if(layout=="TN")g.orientation=Orientation::TN;
    else if(layout=="NT")g.orientation=Orientation::NT;
    else if(layout=="NN")g.orientation=Orientation::NN;
    else if(layout=="TT")g.orientation=Orientation::TT;
    else throw std::invalid_argument("unknown GEMM orientation");
    if(type=="BF16")g.input_type=InputType::BF16;
    else if(type!="FP16")throw std::invalid_argument("unknown GEMM input_type");
    Problem problem{g.m,g.n,g.k,0,0,0,g.orientation,g.input_type};
    g.lda=padded?p.at("lda").u32():(problem.trans_a()?g.k:g.m);
    g.ldb=padded?p.at("ldb").u32():(problem.trans_b()?g.n:g.k);
    g.ldc=padded?p.at("ldc").u32():g.m;
    return g;
}

// The synthetic input generator operates on one buffer at a time.
// Bit zero means K is contiguous. Bit one selects BF16 packing.
template<class Gemm>
unsigned input_flags(const Gemm& g,unsigned role) {
    vurigami_layouts::Problem p{g.m,g.n,g.k,g.lda,g.ldb,g.ldc,g.orientation,g.input_type};
    return unsigned(role==0?p.trans_a():!p.trans_b()) |
           (unsigned(g.input_type==vurigami_layouts::InputType::BF16)<<1);
}
}
