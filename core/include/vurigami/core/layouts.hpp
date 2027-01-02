#pragma once
#include "portable.hpp"
#include <optional>

namespace vurigami_layouts {
inline std::vector<Kernel> kernels(Orientation o,InputType type=InputType::FP16){
    std::vector<Kernel> out;
    if(!cooperative(o,type)){
        if(!name(o) || (type!=InputType::FP16 && type!=InputType::BF16))return out;
        for(unsigned m:{16u,32u,64u})for(unsigned n:{16u,32u,64u}){
            auto k=view(vurigami_sk::Kernel{"portable",n,m,16,1,1},o);
            if(type==InputType::BF16)k.id="bf16_"+k.id;
            portable_geometry(k);
            out.push_back(std::move(k));
        }
        return out;
    }
    if(o==Orientation::TN)for(const auto& k:vurigami_sk::kernels())out.push_back(view(k,o));
    else for(const auto& k:vurigami_nt::kernels())out.push_back(view(k,o));
    return out;
}
inline std::vector<Plan> cooperative_plans(const Problem& p){
    std::vector<Plan> out;
    if(!cooperative(p.orientation,p.input_type) || !p.valid_strides() || !p.fits_index())return out;
    if(p.orientation==Orientation::TN){
        vurigami_sk::Problem b{p.n,p.m,p.k,p.ldb,p.lda,p.ldc};
        std::array<vurigami_sk::Plan,vurigami_sk::max_plans> plans{};
        const auto count=vurigami_sk::enumerate(b,vurigami_sk::profile(),plans.data(),plans.size());
        for(unsigned i=0;i<count;++i)out.push_back(view_plan(plans[i],p.orientation));
    }else{
        vurigami_nt::Problem b{p.n,p.m,p.k,p.ldb,p.lda,p.ldc};
        std::array<vurigami_nt::Plan,vurigami_nt::max_plans> plans{};
        const auto count=vurigami_nt::enumerate(b,vurigami_nt::profile(),plans.data(),plans.size());
        for(unsigned i=0;i<count;++i)out.push_back(view_plan(plans[i],p.orientation));
    }
    return out;
}
inline std::vector<Plan> enumerate(const Problem& p){
    auto plans=cooperative_plans(p);
    if(!plans.empty())return plans;
    plans=portable_plans(p);
    for(auto& plan:plans)portable_geometry(plan.kernel);
    return plans;
}
inline double score(const Problem& p,const Plan& plan,bool warm){
    if(plan.kernel.portable())return portable_score(plan,warm);
    if(p.orientation==Orientation::TN){
        const auto& b=std::get<vurigami_sk::Plan>(plan.backend);auto h=vurigami_sk::profile();
        auto f=vurigami_sk::features({p.n,p.m,p.k,p.ldb,p.lda,p.ldc},h,b,warm);
        double result=0;for(unsigned i=0;i<f.size();++i)result+=f[i]*h.cost[i];return result;
    }
    const auto& b=std::get<vurigami_nt::Plan>(plan.backend);auto h=vurigami_nt::profile();
    auto f=vurigami_nt::features({p.n,p.m,p.k,p.ldb,p.lda,p.ldc},h,b,warm);
    double result=0;for(unsigned i=0;i<f.size();++i)result+=f[i]*h.cost[i];return result;
}

// Keep the fast paths in priority order. Scores are comparable only within
// one family. A device limit can force a fallback even for aligned inputs.
template<class Eligible>
inline std::optional<Plan> select_plan(const Problem& problem,bool matrix,bool direct,
                                       bool warm,unsigned max_groups,Eligible eligible) {
    auto rank=[&](std::vector<Plan> plans)->std::optional<Plan>{
        Plan* best=nullptr;
        double lowest=0;
        for(auto& p:plans) {
            if(p.kernel.portable()) {
                if(direct && !p.kernel.guarded() && p.groups!=p.tiles)continue;
                portable_geometry(p.kernel,direct);
            }
            if(p.groups>max_groups || !eligible(p))continue;
            const double cost=score(problem,p,warm);
            if(!best || cost<lowest || (cost==lowest && p.id<best->id)){
                lowest=cost;
                best=&p;
            }
        }
        if(best)return std::move(*best);
        return std::nullopt;
    };
    if(matrix)if(auto best=rank(cooperative_plans(problem)))return best;
    if(auto best=rank(aligned_portable_plans(problem)))return best;
    return rank(edge_plans(problem,max_groups));
}
}
