#pragma once
#include "plan.hpp"
#include <algorithm>
#include <cmath>

namespace vurigami_layouts {
inline void portable_geometry(vurigami_layouts::Kernel& k,bool direct=false) {
    k.threads = k.tm*k.tn/16;
    k.shared = direct ? 0 : (k.tm+k.tn)*16*sizeof(float);
    k.id = (direct ? "portable_direct_" : "portable_") + k.id;
}

// Reuse the core partition and scratch calculations. A single 16-wide
// scheduling step matches the staging loop, independent of subgroup width.
inline std::vector<vurigami_layouts::Plan> portable_plans(const vurigami_layouts::Problem& p) {
    std::vector<vurigami_layouts::Plan> plans;
    if (!p.valid_format() || !p.m || !p.n || !p.k || !p.valid_strides() ||
        !p.fits_index() || p.lda%8 || p.ldb%8) return plans;
    for (unsigned m : {16u,32u,64u}) for (unsigned n : {16u,32u,64u}) {
        if (p.m%m || p.n%n || p.k%16) continue;
        const uint64_t tiles = uint64_t(p.m/m)*(p.n/n);
        if (tiles>65535) continue;
        const auto work = tiles*(p.k/16);
        // Consider two degrees of Stream-K parallelism for small grids.
        for (unsigned target : {0u,32u,64u}) {
            if (target && (target<=tiles || target>work)) continue;
            const unsigned groups=target?target:unsigned(tiles);
            if (p.orientation!=Orientation::NT) {
                // Only the partition depends on this planner. Physical strides
                // were checked above and are passed unchanged to the shader.
                // Use compact K-major geometry for the TN scheduling model.
                vurigami_sk::Plan plan;
                if (vurigami_sk::make_plan({p.n,p.m,p.k,p.k,p.k,p.ldc}, {},
                                          {"portable",n,m,16,1,1},groups,plan))
                    plans.push_back(vurigami_layouts::view_plan(plan,p.orientation));
            } else {
                vurigami_nt::Plan plan;
                if (vurigami_nt::make_plan({p.n,p.m,p.k,p.ldb,p.lda,p.ldc}, {},
                                          {"portable",n,m,16,1,1},groups,plan))
                    plans.push_back(vurigami_layouts::view_plan(plan,p.orientation));
            }
        }
    }
    if (p.input_type==InputType::BF16) {
        for (auto& plan : plans) {
            plan.kernel.id = "bf16_" + plan.kernel.id;
            plan.id = "bf16_" + plan.id;
        }
    }
    return plans;
}

// Relative cost only. Estimate input traffic, idle lanes in the final wave
// of workgroups and extra FP32 writes/reads for split tiles.
inline double portable_score(const vurigami_layouts::Plan& p,bool warm) {
    const auto& k=p.kernel;
    const double area=double(k.tm)*k.tn;
    const double steps=double(p.tiles)*p.iterations;
    const double waves=std::ceil(p.groups/32.0);
    const double critical=waves*32*std::ceil(steps/p.groups);
    const double traffic=steps*(k.tm+k.tn)*16*2;
    const double reduction=(2.0*p.partial_segments+p.split_tiles)*area*4;
    return critical*area + traffic*(warm?0.5:1.0) + reduction;
}
}
